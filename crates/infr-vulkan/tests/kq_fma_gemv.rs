//! Parity and decode bandwidth for the fp32 K-quant GEMV (`native_gemv_kq_fma.comp`) and its
//! multi-row verify twin (`native_gemv_kq_fma_mrow.comp`), and the tuning parameter that selects
//! them and the two float decode GEMVs that came with them (`gemv.kq_fma`).
//!
//! The recorder-level tests call the kernels directly and run on every device. The adapter-level
//! ones force `gemv.kq_fma` through the tuning override, since the parameter is off by default
//! on a device with an accelerated int8 dot.
//! Run: cargo test -p infr-vulkan --release --test kq_fma_gemv -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::linear::pad_to_u32_align;
use infr_vulkan::VulkanBackend;

struct Rng(u64);
impl Rng {
    fn byte(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u8
    }
    fn f32(&mut self) -> f32 {
        self.byte() as f32 / 128.0 - 1.0
    }
}

/// Valid Q4_K/Q6_K blocks: random payload with small positive scale fields.
fn synth(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let mut rng = Rng(seed);
    let mut out = Vec::with_capacity(n_elems / epb * bpb);
    for _ in 0..n_elems / epb {
        let mut b: Vec<u8> = (0..bpb).map(|_| rng.byte()).collect();
        let d = half::f16::from_f32(0.004 + rng.byte() as f32 * 1e-5).to_le_bytes();
        let m = half::f16::from_f32(0.002 + rng.byte() as f32 * 1e-5).to_le_bytes();
        match dt {
            DType::Q4K => {
                b[0..2].copy_from_slice(&d);
                b[2..4].copy_from_slice(&m);
            }
            DType::Q6K => b[208..210].copy_from_slice(&d),
            _ => unreachable!(),
        }
        out.extend_from_slice(&b);
    }
    out
}

fn upload(be: &VulkanBackend, bytes: &[u8], usage: BufferUsage) -> Box<dyn Buffer> {
    let b = be.alloc(bytes.len(), usage).unwrap();
    be.upload(b.as_ref(), bytes).unwrap();
    b
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_gemv_parity() {
    let be = VulkanBackend::new().unwrap();
    // (in_f, out_f, w_base): an out_f not divisible by NR, an odd block count per row (Q6_K blocks
    // alternate 2-byte alignment), a non-zero weight base, and a multi-superblock row.
    for dt in [DType::Q4K, DType::Q6K] {
        for (in_f, out_f, w_base) in [
            (256, 64, 0),
            (768, 30, 0),
            (2560, 301, 0),
            (768, 40, 768 * 3),
        ] {
            for (res, nr) in [(false, 4), (true, 4), (false, 8), (true, 8)] {
                let n = w_base + in_f * out_f;
                let bank = synth(dt, n, 0x6e ^ (in_f * out_f) as u64 ^ dt as u64);
                let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
                let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
                let mut rng = Rng(7 + in_f as u64);
                let xv: Vec<f32> = (0..in_f).map(|_| rng.f32()).collect();
                let rv: Vec<f32> = (0..out_f).map(|_| rng.f32()).collect();
                let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
                let r = upload(&be, bytemuck::cast_slice(&rv), BufferUsage::Activations);
                let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                let rec = be.recorder().unwrap();
                let rr = res.then_some(r.as_ref());
                rec.linear_kq_fma_nr(
                    dt,
                    w.as_ref(),
                    w_base,
                    x.as_ref(),
                    rr,
                    y.as_ref(),
                    in_f,
                    out_f,
                    nr,
                );
                rec.finish().unwrap();
                let mut got = vec![0f32; out_f];
                be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();
                for o in 0..out_f {
                    let row = &wq[w_base + o * in_f..w_base + (o + 1) * in_f];
                    let mut want: f64 = row
                        .iter()
                        .zip(&xv)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum();
                    if res {
                        want += rv[o] as f64;
                    }
                    let want = want as f32;
                    assert!(
                        (got[o] - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                        "{dt:?} {in_f}x{out_f} w_base {w_base} res {res} nr {nr}: out {o} got {} want {want}",
                        got[o]
                    );
                }
                println!("{dt:?} {in_f}x{out_f} w_base {w_base} res {res} nr {nr}: OK");
            }
        }
    }
}

/// Dispatches recorded into one bench segment at most: enough to average out launch jitter, and
/// few enough that a fast kernel's segment stays short.
const REPS: usize = 32;

/// How long one bench segment may run: the target the backend's own submit splitter holds a
/// submit to (see `SUBMIT_BUDGET_NS` for why). A raw `Recorder` never cuts a segment, so the bench
/// has to keep each one under it itself.
const SEGMENT_BUDGET_SECS: f64 = infr_core::SUBMIT_BUDGET_NS as f64 / 1e9;

/// Dispatches per bench segment, given the measured time of one dispatch: as many as fit in
/// [`SEGMENT_BUDGET_SECS`], at least one and at most [`REPS`]. A zero, negative or NaN time is
/// treated as instantaneous and gets [`REPS`].
fn reps_for(one_dispatch_secs: f64) -> usize {
    if one_dispatch_secs.is_nan() || one_dispatch_secs <= 0.0 {
        return REPS;
    }
    ((SEGMENT_BUDGET_SECS / one_dispatch_secs) as usize).clamp(1, REPS)
}

/// Best-of-three weight bandwidth in GB/s of what `f` records, cycling through `ws`, and the
/// dispatches per segment it used. One dispatch is timed alone first so a segment never outlasts
/// [`SEGMENT_BUDGET_SECS`].
fn time_gbps(
    be: &VulkanBackend,
    wbytes: usize,
    ws: &[Box<dyn Buffer>],
    f: &dyn Fn(&infr_vulkan::Recorder<'_>, &dyn Buffer),
) -> (f64, usize) {
    let run = |reps: usize| {
        let rec = be.recorder().unwrap();
        for i in 0..reps {
            f(&rec, ws[i % ws.len()].as_ref());
        }
        rec.finish().unwrap();
    };
    run(1); // untimed: pipeline creation and first-touch costs stay out of the estimate
    let t = std::time::Instant::now();
    run(1);
    let reps = reps_for(t.elapsed().as_secs_f64());
    run(reps);
    let mut best = 0f64;
    for _ in 0..3 {
        let t = std::time::Instant::now();
        run(reps);
        let s = t.elapsed().as_secs_f64() / reps as f64;
        best = best.max(wbytes as f64 / s / 1e9);
    }
    (best, reps)
}

#[test]
fn bench_segment_reps_fit_the_submit_budget() {
    assert_eq!(reps_for(0.087), 2);
    assert_eq!(reps_for(0.001), REPS);
    assert_eq!(reps_for(0.137), 1);
    assert_eq!(reps_for(10.0), 1);
    assert_eq!(reps_for(SEGMENT_BUDGET_SECS / 2.0), 2);
    assert_eq!(reps_for(SEGMENT_BUDGET_SECS), 1);
    assert_eq!(reps_for(0.0), REPS);
    assert_eq!(reps_for(-1.0), REPS);
    assert_eq!(reps_for(1e-12), REPS);
    assert_eq!(reps_for(f64::NAN), REPS);
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn kq_fma_gemv_bw() {
    let be = VulkanBackend::new().unwrap();
    const N_W: usize = 4;
    for (label, dt, in_f, out_f) in [
        ("gate+up", DType::Q4K, 2560, 20480),
        ("down q4", DType::Q4K, 10240, 2560),
        ("down q6", DType::Q6K, 10240, 2560),
        ("q", DType::Q4K, 2560, 2048),
        ("o", DType::Q4K, 2048, 2560),
        ("lm_head", DType::Q4K, 2560, 262144),
        ("qw gu", DType::Q4K, 2048, 22016),
        ("qw dn q4", DType::Q4K, 11008, 2048),
        ("qw dn q6", DType::Q6K, 11008, 2048),
        ("qw q", DType::Q4K, 2048, 2048),
        ("qw head", DType::Q6K, 2048, 151936),
    ] {
        let bank = synth(dt, in_f * out_f, 3);
        let wbytes = bank.len();
        let n_w = if wbytes > 100 << 20 { 1 } else { N_W };
        let ws: Vec<_> = (0..n_w)
            .map(|_| upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights))
            .collect();
        let xv: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.01).sin()).collect();
        let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let nblk = in_f / 32;
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let time =
            |f: &dyn Fn(&infr_vulkan::Recorder<'_>, &dyn Buffer)| time_gbps(&be, wbytes, &ws, f);
        let (mrow, mrow_reps) = time(&|rec, w| {
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_mrow(
                dt,
                w,
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                1,
                in_f,
                out_f,
            );
        });
        let (fuseq, fuseq_reps) = time(&|rec, w| {
            rec.linear_mmv_mrow_fuseq(dt, w, 0, x.as_ref(), None, y.as_ref(), 1, in_f, out_f)
        });
        let kq = |nr: usize| {
            time(&|rec, w| {
                rec.linear_kq_fma_nr(dt, w, 0, x.as_ref(), None, y.as_ref(), in_f, out_f, nr)
            })
        };
        let ((k4, k4_reps), (k8, k8_reps)) = (kq(4), kq(8));
        let pick = be.recorder().unwrap().kq_fma_gemv_rows(in_f, out_f);
        let best = if pick == 4 { k4 } else { k8 };
        println!(
            "{label:8} {dt:?} {in_f}x{out_f} [{} MiB]: quant_q8+mrow {mrow:4.0}  mrow_fuseq {fuseq:4.0}  kq_fma nr4 {k4:4.0} nr8 {k8:4.0} GB/s  picked nr{pick} ({:+.0}%)  reps {mrow_reps}/{fuseq_reps}/{k4_reps}/{k8_reps} of {REPS}",
            wbytes >> 20,
            (best / mrow - 1.0) * 100.0
        );
    }
}

/// Host reference: dequantized-weight × f32-activation dot, summed in f64.
fn host_dot(wq: &[f32], xv: &[f32]) -> f32 {
    wq.iter()
        .zip(xv)
        .map(|(a, b)| *a as f64 * *b as f64)
        .sum::<f64>() as f32
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_mrow_parity() {
    let be = VulkanBackend::new().unwrap();
    // rows spans MR-grouping edges (1..4 single group, 5..8 two groups, 9..16 the second band);
    // shapes mirror the m=1 test (non-NR-multiple out_f, odd Q6_K block parity, nonzero w_base,
    // multi-superblock rows).
    for dt in [DType::Q4K, DType::Q6K] {
        for (in_f, out_f, w_base) in [
            (256, 64, 0),
            (768, 30, 0),
            (2560, 301, 0),
            (768, 40, 768 * 3),
        ] {
            for rows in [1usize, 2, 3, 4, 5, 7, 8, 9, 13, 16] {
                let n = w_base + in_f * out_f;
                let bank = synth(dt, n, 0x6e ^ (in_f * out_f) as u64 ^ dt as u64);
                let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
                let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
                let mut rng = Rng(7 + in_f as u64 + rows as u64 * 131);
                let xv: Vec<f32> = (0..rows * in_f).map(|_| rng.f32()).collect();
                let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
                let y = be
                    .alloc(rows * out_f * 4, BufferUsage::Activations)
                    .unwrap();
                let rec = be.recorder().unwrap();
                rec.linear_kq_fma_mrow(
                    dt,
                    w.as_ref(),
                    w_base,
                    x.as_ref(),
                    y.as_ref(),
                    rows,
                    in_f,
                    out_f,
                );
                rec.finish().unwrap();
                let mut got = vec![0f32; rows * out_f];
                be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();
                // Against the host f64 reference (the m=1 test's tolerance).
                for r in 0..rows {
                    for o in 0..out_f {
                        let row = &wq[w_base + o * in_f..w_base + (o + 1) * in_f];
                        let want = host_dot(row, &xv[r * in_f..(r + 1) * in_f]);
                        let g = got[r * out_f + o];
                        assert!(
                            (g - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                            "{dt:?} {in_f}x{out_f} w_base {w_base} rows {rows}: ({r},{o}) got {g} want {want}"
                        );
                    }
                }
                // BIT-EXACT against one m=1 dispatch per row: the verify-vs-decode identity
                // contract. The m=1 kernel reads a single row, so stage each row separately.
                let nr = be.recorder().unwrap().kq_fma_gemv_rows(in_f, out_f);
                for r in 0..rows {
                    let xr = upload(
                        &be,
                        bytemuck::cast_slice(&xv[r * in_f..(r + 1) * in_f]),
                        BufferUsage::Activations,
                    );
                    let yr = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                    let rec = be.recorder().unwrap();
                    rec.linear_kq_fma_nr(
                        dt,
                        w.as_ref(),
                        w_base,
                        xr.as_ref(),
                        None,
                        yr.as_ref(),
                        in_f,
                        out_f,
                        nr,
                    );
                    rec.finish().unwrap();
                    let mut want = vec![0f32; out_f];
                    be.download(yr.as_ref(), bytemuck::cast_slice_mut(&mut want))
                        .unwrap();
                    for o in 0..out_f {
                        assert!(
                            got[r * out_f + o] == want[o],
                            "{dt:?} {in_f}x{out_f} w_base {w_base} rows {rows} nr {nr}: ({r},{o}) mrow {} != m1 {}",
                            got[r * out_f + o],
                            want[o]
                        );
                    }
                }
                println!(
                    "{dt:?} {in_f}x{out_f} w_base {w_base} rows {rows}: OK (host + m1-bit-exact)"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn kq_fma_mrow_bw() {
    let be = VulkanBackend::new().unwrap();
    const N_W: usize = 4;
    // Verify-shaped (m = drafts+1): the MTP draft window is <= 7 (spec.k default 6); 13/16 probe
    // the second mrow band.
    for (label, dt, in_f, out_f) in [
        ("down q4", DType::Q4K, 10240, 2560),
        ("down q6", DType::Q6K, 10240, 2560),
        ("q", DType::Q4K, 2560, 2048),
        ("o", DType::Q4K, 2048, 2560),
        ("lm_head", DType::Q4K, 2560, 262144),
    ] {
        let bank = synth(dt, in_f * out_f, 3);
        let wbytes = bank.len();
        let n_w = if wbytes > 100 << 20 { 1 } else { N_W };
        let ws: Vec<_> = (0..n_w)
            .map(|_| upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights))
            .collect();
        for m in [2usize, 4, 7, 8, 13, 16] {
            if m > 8 && out_f > 8192 {
                continue; // outside MROW16_BAND's wide-n cutoff, like the adapter
            }
            let xv: Vec<f32> = (0..m * in_f).map(|i| (i as f32 * 0.01).sin()).collect();
            let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
            let y = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
            let nblk = in_f / 32;
            let qa = be.alloc(m * in_f, BufferUsage::Activations).unwrap();
            let dact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(m * nblk * 2, BufferUsage::Activations).unwrap();
            let time = |f: &dyn Fn(&infr_vulkan::Recorder<'_>, &dyn Buffer)| {
                time_gbps(&be, wbytes, &ws, f)
            };
            let (int8, int8_reps) = time(&|rec, w| {
                rec.quant_q8(
                    x.as_ref(),
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    m,
                    in_f,
                );
                rec.linear_mmv_mrow(
                    dt,
                    w,
                    0,
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    None,
                    y.as_ref(),
                    m,
                    in_f,
                    out_f,
                );
            });
            // f32-dequant mrow: today's path wherever the int8 gate fails (small weights) —
            // and the exact-but-slow fallback the kq tier must beat, not just the int8 one.
            let (deq, deq_reps) = time(&|rec, w| {
                rec.linear_native_mrow(dt, w, 0, x.as_ref(), y.as_ref(), m, in_f, out_f);
            });
            let (kq, kq_reps) = time(&|rec, w| {
                rec.linear_kq_fma_mrow(dt, w, 0, x.as_ref(), y.as_ref(), m, in_f, out_f);
            });
            // The tiled K-quant GEMM reference is not re-landed (its shader came with the
            // prefill tier); the adapter falls through to the per-row GEMV past the mrow bands.
            let gemm: Option<f64> = None;
            println!(
                "{label:8} {dt:?} m={m:<2} [{} MiB]: int8-mrow {int8:5.1}  deq-mrow {deq:5.1}  kq_fma-mrow {kq:5.1} GB/s  kq/int8 {mul:+.0}%{gemm}  reps {int8_reps}/{deq_reps}/{kq_reps} of {REPS}",
                wbytes >> 20,
                mul = (kq / int8 - 1.0) * 100.0,
                gemm = gemm.map(|g| format!("  kq_fma-gemm {g:5.1} GB/s")).unwrap_or_default(),
            );
        }
    }
}

/// A backend on the test environment's device with `gemv.kq_fma` forced to `on`, whatever the
/// device's default: on a device with an accelerated int8 dot the parameter is off, and these
/// tests would otherwise never reach the kernels they are about. `None` (after a printed reason)
/// when no Vulkan device opens.
fn backend_with_kq_fma(on: bool) -> Option<VulkanBackend> {
    let value = if on { "true" } else { "false" };
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemv.kq_fma", value),
        ("gemv.kq_warp", "false"),
    ]);
    let be = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)));
    if be.is_none() {
        eprintln!("skip: no Vulkan device");
    }
    be
}

/// One `Op::Linear` of `m` rows over a `dt` weight, through the adapter.
fn run_linear(
    be: &VulkanBackend,
    dt: DType,
    w_bytes: &[u8],
    x: &[f32],
    (m, in_f, out_f): (usize, usize, usize),
    mtp_verify: bool,
) -> Vec<f32> {
    use infr_core::graph::{Graph, Op};
    use infr_core::tensor::TensorDesc;
    let mut g = Graph::new();
    g.mtp_verify = mtp_verify;
    let xid = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wid = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xid,
        weight: wid,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    infr_testkit::run_graph(
        be,
        &g,
        &[(xid, infr_testkit::f32_bytes(x)), (wid, w_bytes.to_vec())],
        dst,
        m * out_f,
    )
}

/// The kernels of the `gemv.kq_fma` family among those `be` has built.
fn built_kq_fma_family(be: &VulkanBackend) -> Vec<&'static str> {
    be.built_kernel_names()
        .into_iter()
        .filter(|n| {
            n.starts_with("native_gemv_kq_fma") || *n == "linear_f32_mo" || *n == "linear_bf16"
        })
        .collect()
}

/// MTP verify shapes, in and out of the int8 multi-row bands: the bands stop at 8192 outputs
/// from 5 rows up, and their 9..=16 row tier needs a weight of 8M elements; a verify batch has
/// to take the fp32 kernel at all of these when decode does.
const VERIFY_SHAPES: [(usize, usize, usize); 7] = [
    (2, 2048, 4096),
    (7, 2048, 4096),
    (8, 2048, 4101),
    (13, 1024, 8192),
    (7, 256, 8448),  // 5..=8 rows past the bands' output width
    (13, 256, 1024), // 9..=16 rows under the int8 tier's weight size floor
    (16, 256, 8448), // both
];

/// End-to-end through the adapter: an MTP-verify-flagged graph (`Graph::mtp_verify`, the
/// speculative-verify batched forward, m = drafts+1 rows) must take the fp32 kq_fma mrow kernel
/// where `gemv.kq_fma` is on. Scored TIGHT (rel 1e-5): the int8 mrow this replaces carries
/// activation-quant noise ~1e-3, so it cannot pass, and the kernel the run built is asserted
/// beside it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_mtp_verify_tight() {
    let Some(be) = backend_with_kq_fma(true) else {
        return;
    };
    for dt in [DType::Q4K, DType::Q6K] {
        for (m, in_f, out_f) in VERIFY_SHAPES {
            let case = infr_testkit::LinearCase::new(dt, m, in_f, out_f).with_seed(0x9e7);
            let (w_bytes, x) = infr_testkit::case_inputs(case);
            let w_ref = infr_testkit::dequant_oracle(dt, &w_bytes);
            let want = infr_testkit::ref_linear(&x, &w_ref, m, in_f, out_f);
            let got = run_linear(&be, dt, &w_bytes, &x, (m, in_f, out_f), true);
            let abs = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let ref_mag = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let rel = abs / ref_mag.max(1e-3);
            assert!(
                ref_mag > 1e-3 && rel < 1e-5,
                "{dt:?} verify m={m} {in_f}x{out_f}: rel={rel:.3e} abs={abs:.3e} — not fp32-exact"
            );
            println!("{dt:?} verify m={m} {in_f}x{out_f}: rel={rel:.3e} OK (fp32 arm)");
        }
    }
    let built = built_kq_fma_family(&be);
    assert!(
        built
            .iter()
            .all(|n| n.starts_with("native_gemv_kq_fma_mrow"))
            && !built.is_empty(),
        "the verify batches built {built:?}, not only the fp32 multi-row GEMV"
    );
}

/// The contract the verify twin exists for, through the adapter: every row of an MTP verify
/// batch equals, bit for bit, the decode `Linear` of that row alone, at shapes in and out of the
/// int8 multi-row bands.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_verify_rows_match_decode_rows() {
    let Some(be) = backend_with_kq_fma(true) else {
        return;
    };
    for dt in [DType::Q4K, DType::Q6K] {
        for (m, in_f, out_f) in VERIFY_SHAPES {
            let case = infr_testkit::LinearCase::new(dt, m, in_f, out_f).with_seed(0x51d);
            let (w_bytes, x) = infr_testkit::case_inputs(case);
            let verify = run_linear(&be, dt, &w_bytes, &x, (m, in_f, out_f), true);
            for r in 0..m {
                let xr = &x[r * in_f..(r + 1) * in_f];
                let decode = run_linear(&be, dt, &w_bytes, xr, (1, in_f, out_f), false);
                let differs = decode
                    .iter()
                    .zip(&verify[r * out_f..(r + 1) * out_f])
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    differs, None,
                    "{dt:?} m={m} {in_f}x{out_f}: verify row {r} differs from its decode row at \
                     output {differs:?}"
                );
            }
            println!("{dt:?} m={m} {in_f}x{out_f}: every verify row is its decode row");
        }
    }
    let built = built_kq_fma_family(&be);
    assert!(
        built
            .iter()
            .any(|n| n.starts_with("native_gemv_kq_fma_mrow"))
            && built.iter().any(|n| !n.contains("_mrow")),
        "expected the decode GEMV and its multi-row twin, built {built:?}"
    );
}

/// `gemv.kq_fma` is the one switch for the whole family: on, a one-row K-quant, f32 and bf16
/// `Linear` each take their fp32 decode kernel; off, none of those kernels is built and the
/// kernels the device was tuned with before them run instead. Both sides must agree with the
/// host reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_parameter_selects_the_decode_gemvs() {
    const IN_F: usize = 512;
    const OUT_F: usize = 96;
    let x = infr_testkit::gen_f32(IN_F, 3);
    let vals = infr_testkit::gen_f32(OUT_F * IN_F, 7);
    let f32_w: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    // bf16 is the top half of an f32: keep those bits, and score against the value they hold.
    let bf16_w: Vec<u8> = vals
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let bf16_vals: Vec<f32> = vals
        .iter()
        .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
        .collect();
    let (q4k_w, _) =
        infr_testkit::case_inputs(infr_testkit::LinearCase::new(DType::Q4K, 1, IN_F, OUT_F));
    let q4k_vals = infr_testkit::dequant_oracle(DType::Q4K, &q4k_w);
    let cases: [(DType, &[u8], &[f32], &str); 3] = [
        (DType::F32, &f32_w, &vals, "linear_f32_mo"),
        (DType::Bf16, &bf16_w, &bf16_vals, "linear_bf16"),
        (DType::Q4K, &q4k_w, &q4k_vals, "native_gemv_kq_fma_q4k"),
    ];
    for on in [true, false] {
        let Some(be) = backend_with_kq_fma(on) else {
            return;
        };
        for (dt, w_bytes, w_vals, _) in cases {
            let want = infr_testkit::ref_linear(&x, w_vals, 1, IN_F, OUT_F);
            let got = run_linear(&be, dt, w_bytes, &x, (1, IN_F, OUT_F), false);
            // The off side of Q4_K may be an int8 kernel, which quantizes the activations.
            let tol = if dt == DType::Q4K && !on { 2e-2 } else { 1e-4 };
            let ref_mag = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
            for (o, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= tol * ref_mag,
                    "{dt:?} gemv.kq_fma={on}: output {o} is {g}, the host reference {w}"
                );
            }
        }
        let built = built_kq_fma_family(&be);
        if on {
            for (dt, .., kernel) in cases {
                assert!(
                    built.iter().any(|n| n.starts_with(kernel)),
                    "gemv.kq_fma=true: the {dt:?} decode Linear did not build {kernel} ({built:?})"
                );
            }
        } else {
            assert!(built.is_empty(), "gemv.kq_fma=false still built {built:?}");
        }
        println!("gemv.kq_fma={on}: built {built:?}");
    }
}

/// GPU parity for the 1-warp fp32 K-quant decode GEMV (`native_gemv_kq_warp.comp`) and its
/// bit-identical multi-row MTP-verify twin (`native_gemv_kq_warp_mrow.comp`):
/// 1. `linear_kq_warp_nr` matches the host f64 dequant reference for Q4_K and Q6_K, NR = 2 and 4,
///    res = false and true, across multiple shapes (including odd `out_f` tails and nonzero `w_base`).
/// 2. `linear_kq_warp_mrow_nr` (rows = 2, 4, 7) is 100% bit-identical row-for-row to
///    `linear_kq_warp_nr` for both Q4_K and Q6_K and both NR = 2 and NR = 4.
/// 3. Through the adapter, `gemv.kq_warp=true` selects `native_gemv_kq_warp` (decode) and
///    `native_gemv_kq_warp_mrow` (MTP verify) at `gemv.kq_warp_rows={2,4}` with bit-identical rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_warp_gemv_and_mrow_parity() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(
        infr_testkit::gpu_env::env_config_with_tune(&[]),
    ))) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    let shapes = [
        (256usize, 13usize, 0usize),
        (512, 257, 0),
        (1024, 64, 256),
        (1536, 37, 256),
        (3072, 13, 0),
    ];
    for dt in [DType::Q4K, DType::Q6K] {
        for (in_f, out_f, w_base) in shapes {
            let n = w_base + in_f * out_f;
            let bank = synth(dt, n, 0x9b ^ (in_f * out_f) as u64 ^ dt as u64);
            let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
            let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
            let mut rng = Rng(17 + in_f as u64 + out_f as u64);
            let xv: Vec<f32> = (0..in_f).map(|_| rng.f32()).collect();
            let rv: Vec<f32> = (0..out_f).map(|_| rng.f32()).collect();
            let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
            let r = upload(&be, bytemuck::cast_slice(&rv), BufferUsage::Activations);
            let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

            for nr in [2usize, 4] {
                for res in [false, true] {
                    let rec = be.recorder().unwrap();
                    let rr = res.then_some(r.as_ref());
                    rec.linear_kq_warp_nr(
                        dt,
                        w.as_ref(),
                        w_base,
                        x.as_ref(),
                        rr,
                        y.as_ref(),
                        in_f,
                        out_f,
                        nr,
                    );
                    rec.finish().unwrap();
                    let mut got = vec![0f32; out_f];
                    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                        .unwrap();
                    for o in 0..out_f {
                        let row = &wq[w_base + o * in_f..w_base + (o + 1) * in_f];
                        let mut want: f64 = row
                            .iter()
                            .zip(&xv)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum();
                        if res {
                            want += rv[o] as f64;
                        }
                        let want = want as f32;
                        assert!(
                            (got[o] - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                            "kq_warp {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} res {res}: \
                             out {o} got {} want {want}",
                            got[o]
                        );
                    }
                }
            }
            println!("kq_warp m=1 {dt:?} {in_f}x{out_f} w_base {w_base}: OK");
        }
    }

    // Multi-row MTP-verify twin: host parity + 100% bit-identical to m=1 decode row-for-row.
    for dt in [DType::Q4K, DType::Q6K] {
        for (in_f, out_f, w_base) in [(256usize, 13usize, 0usize), (1536, 257, 256), (3072, 37, 0)]
        {
            let n = w_base + in_f * out_f;
            let bank = synth(dt, n, 0x4c ^ (in_f * out_f) as u64 ^ dt as u64);
            let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
            let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
            for nr in [2usize, 4] {
                for rows in [2usize, 4, 7] {
                    let mut rng = Rng(31 + in_f as u64 + rows as u64 * 97 + nr as u64);
                    let xv: Vec<f32> = (0..rows * in_f).map(|_| rng.f32()).collect();
                    let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
                    let y = be
                        .alloc(rows * out_f * 4, BufferUsage::Activations)
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    rec.linear_kq_warp_mrow_nr(
                        dt,
                        w.as_ref(),
                        w_base,
                        x.as_ref(),
                        y.as_ref(),
                        rows,
                        in_f,
                        out_f,
                        nr,
                    );
                    rec.finish().unwrap();
                    let mut got = vec![0f32; rows * out_f];
                    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                        .unwrap();
                    for r in 0..rows {
                        let xr = &xv[r * in_f..(r + 1) * in_f];
                        let xrb = upload(&be, bytemuck::cast_slice(xr), BufferUsage::Activations);
                        let yrb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                        let rec = be.recorder().unwrap();
                        rec.linear_kq_warp_nr(
                            dt,
                            w.as_ref(),
                            w_base,
                            xrb.as_ref(),
                            None,
                            yrb.as_ref(),
                            in_f,
                            out_f,
                            nr,
                        );
                        rec.finish().unwrap();
                        let mut m1 = vec![0f32; out_f];
                        be.download(yrb.as_ref(), bytemuck::cast_slice_mut(&mut m1))
                            .unwrap();
                        for o in 0..out_f {
                            let row = &wq[w_base + o * in_f..w_base + (o + 1) * in_f];
                            let want = host_dot(row, xr);
                            let g = got[r * out_f + o];
                            assert!(
                                (g - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                                "kq_warp_mrow {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} \
                                 rows {rows}: ({r},{o}) got {g} want {want}"
                            );
                            assert_eq!(
                                g.to_bits(),
                                m1[o].to_bits(),
                                "kq_warp_mrow {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} \
                                 rows {rows}: ({r},{o}) mrow {g} ({:#x}) != m1 {} ({:#x})",
                                g.to_bits(),
                                m1[o],
                                m1[o].to_bits()
                            );
                        }
                    }
                    println!(
                        "kq_warp_mrow {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} rows {rows}: \
                         OK (host + m1-bit-exact)"
                    );
                }
            }
        }
    }

    // Adapter routing check: `gemv.kq_warp=true` selects `native_gemv_kq_warp` and its mrow twin.
    for nr in ["2", "4"] {
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
            ("gemv.kq_warp", "true"),
            ("gemv.kq_warp_rows", nr),
        ]);
        let Some(abe) =
            infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        for dt in [DType::Q4K, DType::Q6K] {
            let (m, in_f, out_f) = (4usize, 512usize, 37usize);
            let case = infr_testkit::LinearCase::new(dt, m, in_f, out_f).with_seed(0x77);
            let (w_bytes, x) = infr_testkit::case_inputs(case);
            let verify = run_linear(&abe, dt, &w_bytes, &x, (m, in_f, out_f), true);
            for r in 0..m {
                let xr = &x[r * in_f..(r + 1) * in_f];
                let decode = run_linear(&abe, dt, &w_bytes, xr, (1, in_f, out_f), false);
                for o in 0..out_f {
                    assert_eq!(
                        decode[o].to_bits(),
                        verify[r * out_f + o].to_bits(),
                        "adapter kq_warp nr={nr} {dt:?}: row {r} out {o} mismatch"
                    );
                }
            }
        }
        let built = abe.built_kernel_names();
        let suf = if nr == "4" { "_nr4" } else { "" };
        for want in [
            format!("native_gemv_kq_warp_q4k{suf}"),
            format!("native_gemv_kq_warp_q6k{suf}"),
            format!("native_gemv_kq_warp_mrow_q4k{suf}"),
            format!("native_gemv_kq_warp_mrow_q6k{suf}"),
        ] {
            assert!(
                built.contains(&want.as_str()),
                "adapter gemv.kq_warp=true nr={nr} missing {want} in {built:?}"
            );
        }
        println!("adapter gemv.kq_warp=true nr={nr}: OK ({built:?})");
    }
}
