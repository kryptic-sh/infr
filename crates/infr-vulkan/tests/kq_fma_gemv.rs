#![cfg(not(target_os = "macos"))]
//! Parity and decode bandwidth for the fp32 K-quant GEMV (`native_gemv_kq_fma.comp`) and its
//! multi-row verify twin (`native_gemv_kq_fma_mrow.comp`), and the tuning parameter that selects
//! them and the two float decode GEMVs that came with them (`gemv.kq_fma`).
//!
//! The recorder-level tests call the kernels directly and run on every device. The adapter-level
//! ones force `gemv.kq_fma` through the tuning override, since the parameter is off by default
//! on a device with an accelerated int8 dot.
//! The `_bw` tests time only under `INFR_MEASURE=1`.
//! Run: INFR_MEASURE=1 cargo test -p infr-vulkan --release --test kq_fma_gemv -- --ignored --nocapture
use infr_core::DType;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;

struct Rng(rngr::Lcg64);
impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }
    fn f32(&mut self) -> f32 {
        self.byte() as f32 / 128.0 - 1.0
    }
}

/// Valid Q4_K/Q6_K blocks: random payload with small positive scale fields.
fn synth(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let mut rng = Rng(rngr::Lcg64::new(seed));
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

/// The shape of the parity tests' wide case: at four columns a workgroup it needs more groups
/// than one dimension of a dispatch holds.
const WIDE_IN_F: usize = 256;
const WIDE_OUT_F: usize = 262_144;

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
                let mut rng = Rng(rngr::Lcg64::new(7 + in_f as u64));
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

    // A grid past the 1-D group limit, which the recorder splits in two dimensions.
    let dt = DType::Q4K;
    let bank = synth(dt, WIDE_IN_F * WIDE_OUT_F, 0x71de);
    let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
    let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
    let mut rng = Rng(rngr::Lcg64::new(11));
    let xv: Vec<f32> = (0..WIDE_IN_F).map(|_| rng.f32()).collect();
    let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
    let y = upload(
        &be,
        bytemuck::cast_slice(&vec![f32::NAN; WIDE_OUT_F]),
        BufferUsage::Activations,
    );
    let rec = be.recorder().unwrap();
    rec.linear_kq_fma_nr(
        dt,
        w.as_ref(),
        0,
        x.as_ref(),
        None,
        y.as_ref(),
        WIDE_IN_F,
        WIDE_OUT_F,
        4,
    );
    rec.finish().unwrap();
    let mut got = vec![0f32; WIDE_OUT_F];
    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for (o, (row, g)) in wq.as_chunks::<WIDE_IN_F>().0.iter().zip(&got).enumerate() {
        let want = host_dot(row, &xv);
        assert!(
            (g - want).abs() <= 1e-4 + 1e-4 * want.abs(),
            "{dt:?} {WIDE_IN_F}x{WIDE_OUT_F}: out {o} got {g} want {want}"
        );
    }
    println!("{dt:?} {WIDE_IN_F}x{WIDE_OUT_F}: OK");
}

/// Dispatches one bench sample records: enough to average out launch jitter. The runner cuts them
/// into segments by measured GPU time, so a slow kernel at this count stays inside the submit
/// budget.
const REPS: usize = 32;

/// Best-of-three weight bandwidth in GB/s of what `f` records, cycling through `ws`, and the
/// segments the last sample was cut into. The window is the host one, recording and submission
/// included, as the device pages were recorded with. One untimed run first keeps pipeline creation
/// and first-touch costs out of the runner's probe.
fn time_gbps(
    be: &VulkanBackend,
    wbytes: usize,
    ws: &[Box<dyn Buffer>],
    f: &dyn Fn(&infr_vulkan::Recorder<'_>, &dyn Buffer),
) -> (f64, usize) {
    let run = || {
        infr_vulkan::bench::run(be, REPS, |rec, k| {
            f(rec, ws[k % ws.len()].as_ref());
            Ok(())
        })
        .unwrap()
    };
    run();
    let mut segments = 0;
    let best = infr_testkit::bench::best_of(3, || {
        let report = run();
        segments = report.segments();
        report.host_per_op()
    });
    (infr_testkit::bench::gbps(wbytes, best), segments)
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn kq_fma_gemv_bw() {
    if infr_testkit::measurement_only() {
        return;
    }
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
        let (mrow, mrow_segs) = time(&|rec, w| {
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
        let (fuseq, fuseq_segs) = time(&|rec, w| {
            rec.linear_mmv_mrow_fuseq(dt, w, 0, x.as_ref(), None, y.as_ref(), 1, in_f, out_f)
        });
        let kq = |nr: usize| {
            time(&|rec, w| {
                rec.linear_kq_fma_nr(dt, w, 0, x.as_ref(), None, y.as_ref(), in_f, out_f, nr)
            })
        };
        let ((k4, k4_segs), (k8, k8_segs)) = (kq(4), kq(8));
        let pick = be.recorder().unwrap().kq_fma_gemv_rows(in_f, out_f);
        let best = if pick == 4 { k4 } else { k8 };
        println!(
            "{label:8} {dt:?} {in_f}x{out_f} [{} MiB]: quant_q8+mrow {mrow:4.0}  mrow_fuseq {fuseq:4.0}  kq_fma nr4 {k4:4.0} nr8 {k8:4.0} GB/s  picked nr{pick} ({:+.0}%)  segments {mrow_segs}/{fuseq_segs}/{k4_segs}/{k8_segs} of {REPS} ops",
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
                let mut rng = Rng(rngr::Lcg64::new(7 + in_f as u64 + rows as u64 * 131));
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

    // The two-dimensional grid of the m=1 test's wide case, in this shader: one row group.
    const ROWS: usize = 4;
    let dt = DType::Q4K;
    let bank = synth(dt, WIDE_IN_F * WIDE_OUT_F, 0x72de);
    let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
    let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
    let mut rng = Rng(rngr::Lcg64::new(13));
    let xv: Vec<f32> = (0..ROWS * WIDE_IN_F).map(|_| rng.f32()).collect();
    let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
    let y = upload(
        &be,
        bytemuck::cast_slice(&vec![f32::NAN; ROWS * WIDE_OUT_F]),
        BufferUsage::Activations,
    );
    let rec = be.recorder().unwrap();
    rec.linear_kq_fma_mrow_nr(
        dt,
        w.as_ref(),
        0,
        x.as_ref(),
        y.as_ref(),
        ROWS,
        WIDE_IN_F,
        WIDE_OUT_F,
        4,
    );
    rec.finish().unwrap();
    let mut got = vec![0f32; ROWS * WIDE_OUT_F];
    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for (r, got_row) in got.as_chunks::<WIDE_OUT_F>().0.iter().enumerate() {
        let xr = &xv[r * WIDE_IN_F..(r + 1) * WIDE_IN_F];
        let rows = wq.as_chunks::<WIDE_IN_F>().0.iter();
        for (o, (row, g)) in rows.zip(got_row).enumerate() {
            let want = host_dot(row, xr);
            assert!(
                (g - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                "{dt:?} {WIDE_IN_F}x{WIDE_OUT_F} rows {ROWS}: ({r},{o}) got {g} want {want}"
            );
        }
    }
    println!("{dt:?} {WIDE_IN_F}x{WIDE_OUT_F} rows {ROWS}: OK");
}

/// Columns of the int8 activations that share one scale.
const Q8_BLOCK: usize = 32;

/// The bound on [`int8_gemv_error`]: what the kernel rounds in f32.
const INT8_GEMV_MAX_ERROR: f64 = 2e-3;

/// How far `got` is from the int8 GEMV of one row on the host: the worst difference over the RMS
/// of the host's outputs. An activation is its code (`qa`) times the scale of its block (`dact`,
/// f16 bytes); `wq` holds one dequantized weight row per output. A NaN output gives NaN, which no
/// `<` bound passes.
fn int8_gemv_error(wq: &[f32], qa: &[u8], dact: &[u8], got: &[f32]) -> f64 {
    let acts: Vec<f64> = qa
        .chunks(Q8_BLOCK)
        .zip(dact.as_chunks::<2>().0)
        .flat_map(|(codes, scale)| {
            let scale = f64::from(half::f16::from_le_bytes(*scale).to_f32());
            codes.iter().map(move |&c| f64::from(c as i8) * scale)
        })
        .collect();
    let (mut worst, mut sumsq) = (0f64, 0f64);
    for (row, &g) in wq.chunks(acts.len()).zip(got) {
        let want: f64 = row.iter().zip(&acts).map(|(&w, &a)| f64::from(w) * a).sum();
        worst = infr_testkit::nan_max64(worst, (f64::from(g) - want).abs());
        sumsq += want * want;
    }
    worst / (sumsq / got.len() as f64).sqrt()
}

/// [`int8_gemv_error`] goes far past its bound when an output is computed from the weight row that
/// a one-dimensional index would give: the grid holds 65535 groups of two outputs.
#[test]
fn the_int8_gemv_check_refuses_a_weight_row_taken_modulo_the_first_grid_dimension() {
    const WRAP: usize = 2 * 65535;
    let mut rng = Rng(rngr::Lcg64::new(13));
    let wq: Vec<f32> = (0..WIDE_IN_F * WIDE_OUT_F).map(|_| rng.f32()).collect();
    let qa: Vec<u8> = (0..WIDE_IN_F).map(|i| (i * 37) as u8).collect();
    let scale = half::f16::from_f32(1.0 / 128.0).to_le_bytes();
    let dact = scale.repeat(WIDE_IN_F / Q8_BLOCK);

    let dot = |o: usize| {
        let row = &wq[o * WIDE_IN_F..(o + 1) * WIDE_IN_F];
        let acts = qa.iter().map(|&c| f32::from(c as i8) / 128.0);
        row.iter().zip(acts).map(|(w, a)| w * a).sum::<f32>()
    };
    let right: Vec<f32> = (0..WIDE_OUT_F).map(dot).collect();
    let wrapped: Vec<f32> = (0..WIDE_OUT_F).map(|o| dot(o % WRAP)).collect();

    let ok = int8_gemv_error(&wq, &qa, &dact, &right);
    let bad = int8_gemv_error(&wq, &qa, &dact, &wrapped);
    println!("int8 GEMV check: right {ok:.3e}, weight row modulo {WRAP} {bad:.3e}");
    assert!(ok < INT8_GEMV_MAX_ERROR, "the right outputs: {ok:.3e}");
    assert!(
        bad > 100.0 * INT8_GEMV_MAX_ERROR,
        "the wrapped row: {bad:.3e}"
    );
}

/// The f32 dequantizing multi-row GEMV and the int8 one, in both its layouts, at a width whose
/// grid is split in two dimensions: each against the host, and each int8 row also against the same
/// row dispatched alone.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn multi_row_dequant_and_int8_gemvs_hold_past_the_group_limit() {
    const ROWS: usize = 4;
    let dt = DType::Q4K;
    let bank = synth(dt, WIDE_IN_F * WIDE_OUT_F, 0x72de);
    let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
    let mut rng = Rng(rngr::Lcg64::new(13));
    let xv: Vec<f32> = (0..ROWS * WIDE_IN_F).map(|_| rng.f32()).collect();

    {
        let be = VulkanBackend::new().unwrap();
        let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
        let x = upload(&be, bytemuck::cast_slice(&xv), BufferUsage::Activations);
        let y = upload(
            &be,
            bytemuck::cast_slice(&vec![f32::NAN; ROWS * WIDE_OUT_F]),
            BufferUsage::Activations,
        );
        let rec = be.recorder().unwrap();
        rec.linear_native_mrow(
            dt,
            w.as_ref(),
            0,
            x.as_ref(),
            None,
            y.as_ref(),
            ROWS,
            WIDE_IN_F,
            WIDE_OUT_F,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; ROWS * WIDE_OUT_F];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for (r, got_row) in got.as_chunks::<WIDE_OUT_F>().0.iter().enumerate() {
            let xr = &xv[r * WIDE_IN_F..(r + 1) * WIDE_IN_F];
            let rows = wq.as_chunks::<WIDE_IN_F>().0.iter();
            for (o, (row, g)) in rows.zip(got_row).enumerate() {
                let want = host_dot(row, xr);
                assert!(
                    (g - want).abs() <= 1e-4 + 1e-4 * want.abs(),
                    "native mrow {WIDE_IN_F}x{WIDE_OUT_F}: ({r},{o}) got {g} want {want}"
                );
            }
        }
        println!("{dt:?} {WIDE_IN_F}x{WIDE_OUT_F} native mrow rows {ROWS}: OK");
    }

    // Each layout of the int8 GEMV has a `main()` and a two-dimensional index of its own.
    for (o4, kernel) in [
        (false, "native_mmv_mrow_q4k_m4"),
        (true, "native_mmv_mrow_q4k_o4_m4"),
    ] {
        let mut cfg = infr_testkit::env_config();
        let vk = &mut cfg.kernels.vulkan;
        vk.tune.pin("mmv_mrow.o4_all_widths", &o4.to_string());
        if !o4 {
            vk.tune.pin("mmv_mrow.o4_max_in_f", "0");
        }
        vk.tune.pin("mmv_mrow.m4", "true");
        vk.tune.pin("mmv_mrow.q4k_packed_meta", "false");
        vk.tune.pin("mmv_mrow.m1_decode", "false");
        let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        if !be.capabilities().i8_dot {
            infr_testkit::note_skip(&"the int8 mrow GEMV needs packed int8 dot");
            return;
        }
        let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
        let int8 = |xv: &[f32], rows: usize| {
            let x = upload(&be, bytemuck::cast_slice(xv), BufferUsage::Activations);
            let qa = be
                .alloc(rows * WIDE_IN_F, BufferUsage::Activations)
                .unwrap();
            let blocks = rows * WIDE_IN_F / Q8_BLOCK;
            let dact = be.alloc(blocks * 2, BufferUsage::Activations).unwrap();
            let sact = be.alloc(blocks * 2, BufferUsage::Activations).unwrap();
            let y = upload(
                &be,
                bytemuck::cast_slice(&vec![f32::NAN; rows * WIDE_OUT_F]),
                BufferUsage::Activations,
            );
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                rows,
                WIDE_IN_F,
            );
            rec.linear_mmv_mrow(
                dt,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                rows,
                WIDE_IN_F,
                WIDE_OUT_F,
            );
            rec.finish().unwrap();
            let mut out = vec![0f32; rows * WIDE_OUT_F];
            be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            let mut codes = vec![0u8; rows * WIDE_IN_F];
            be.download(qa.as_ref(), &mut codes).unwrap();
            let mut scales = vec![0u8; blocks * 2];
            be.download(dact.as_ref(), &mut scales).unwrap();
            (out, codes, scales)
        };
        let (several, codes, scales) = int8(&xv, ROWS);
        let host_rows = several
            .as_chunks::<WIDE_OUT_F>()
            .0
            .iter()
            .zip(codes.as_chunks::<WIDE_IN_F>().0)
            .zip(scales.chunks(WIDE_IN_F / Q8_BLOCK * 2));
        for (r, ((got_row, qa), dact)) in host_rows.enumerate() {
            let err = int8_gemv_error(&wq, qa, dact, got_row);
            assert!(
                err < INT8_GEMV_MAX_ERROR,
                "{kernel} {WIDE_IN_F}x{WIDE_OUT_F}: row {r} is {err:.3e} from the host"
            );
        }
        for (r, (got_row, xr)) in several
            .as_chunks::<WIDE_OUT_F>()
            .0
            .iter()
            .zip(xv.as_chunks::<WIDE_IN_F>().0)
            .enumerate()
        {
            let one = int8(xr, 1).0;
            for (o, (g, v)) in got_row.iter().zip(&one).enumerate() {
                assert!(
                    (g - v).abs() <= 1e-4 * v.abs().max(1.0),
                    "{kernel} {WIDE_IN_F}x{WIDE_OUT_F}: ({r},{o}) got {g}, alone {v}"
                );
            }
        }
        let built = be.built_kernel_names();
        assert!(built.contains(&kernel), "`{kernel}` did not run: {built:?}");
        println!("{kernel} {WIDE_IN_F}x{WIDE_OUT_F} rows {ROWS}: OK");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn kq_fma_mrow_bw() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = VulkanBackend::new().unwrap();
    const N_W: usize = 4;
    // The most rows `linear_native_mrow` takes (the crate's `GEMV_MROW_ROWS`, which the recorder
    // refuses past); the int8 and kq_fma arms take more.
    const NATIVE_MROW_ROWS: usize = 8;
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
            let (int8, int8_segs) = time(&|rec, w| {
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
            let (deq, deq_segs) = if m <= NATIVE_MROW_ROWS {
                let (gbps, segs) = time(&|rec, w| {
                    rec.linear_native_mrow(dt, w, 0, x.as_ref(), None, y.as_ref(), m, in_f, out_f);
                });
                (format!("{gbps:5.1}"), segs.to_string())
            } else {
                ("    -".to_owned(), "-".to_owned())
            };
            let (kq, kq_segs) = time(&|rec, w| {
                rec.linear_kq_fma_mrow(dt, w, 0, x.as_ref(), y.as_ref(), m, in_f, out_f);
            });
            println!(
                "{label:8} {dt:?} m={m:<2} [{} MiB]: int8-mrow {int8:5.1}  deq-mrow {deq}  \
                 kq_fma-mrow {kq:5.1} GB/s  kq/int8 {mul:+.0}%  \
                 segments {int8_segs}/{deq_segs}/{kq_segs} of {REPS} ops",
                wbytes >> 20,
                mul = (kq / int8 - 1.0) * 100.0,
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
        infr_testkit::note_skip(&"no Vulkan device");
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
            n.starts_with("native_gemv_kq_fma")
                || *n == "native_gemv_f32_mo"
                || *n == "native_gemv_bf16_anyk"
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

/// The largest absolute error of `got` against `want`, that error relative to the largest
/// reference magnitude, and that magnitude. A NaN output makes both errors NaN, and an output of
/// another length than `want` panics.
fn verify_error(want: &[f32], got: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), want.len(), "output values for reference values");
    let abs = want
        .iter()
        .zip(got)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, infr_testkit::nan_max);
    let ref_mag = want
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, infr_testkit::nan_max);
    (abs, abs / ref_mag.max(1e-3), ref_mag)
}

#[test]
fn a_nan_output_is_not_within_the_verify_bound() {
    let want = [1.0f32, -2.0, 3.0];
    for got in infr_testkit::nan_plants(&want) {
        let (abs, rel, _) = verify_error(&want, &got);
        assert!(abs.is_nan() && rel.is_nan(), "{got:?}: abs={abs} rel={rel}");
    }
}

#[test]
#[should_panic(expected = "output values for reference values")]
fn a_short_output_is_not_scored_by_the_verify_bound() {
    verify_error(&[1.0, 2.0], &[1.0]);
}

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
            let (abs, rel, ref_mag) = verify_error(&want, &got);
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
/// kernels the device was tuned with before them run instead. The K-quant side agrees with the
/// host reference; how near the f32 and bf16 kernels are to the exact sum is `kernel_precision`'s
/// (src/kernel_precision/float_linear.rs, case `float_gemv`, which runs both with `gemv.kq_fma`
/// on), so this test only runs them and checks which kernels were built.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_parameter_selects_the_decode_gemvs() {
    const IN_F: usize = 512;
    const OUT_F: usize = 96;
    let x = infr_testkit::gen_f32(IN_F, 3);
    let vals = infr_testkit::gen_f32(OUT_F * IN_F, 7);
    let f32_w: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    // bf16 is the top half of an f32.
    let bf16_w: Vec<u8> = vals
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let (q4k_w, _) =
        infr_testkit::case_inputs(infr_testkit::LinearCase::new(DType::Q4K, 1, IN_F, OUT_F));
    let q4k_vals = infr_testkit::dequant_oracle(DType::Q4K, &q4k_w);
    let cases: [(DType, &[u8], &str); 3] = [
        (DType::F32, &f32_w, "native_gemv_f32_mo"),
        (DType::Bf16, &bf16_w, "native_gemv_bf16_anyk"),
        (DType::Q4K, &q4k_w, "native_gemv_kq_fma_q4k"),
    ];
    for on in [true, false] {
        let Some(be) = backend_with_kq_fma(on) else {
            return;
        };
        for (dt, w_bytes, _) in cases {
            let got = run_linear(&be, dt, w_bytes, &x, (1, IN_F, OUT_F), false);
            if dt != DType::Q4K {
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{dt:?} gemv.kq_fma={on}: a non-finite output"
                );
                continue;
            }
            let want = infr_testkit::ref_linear(&x, &q4k_vals, 1, IN_F, OUT_F);
            // The off side of Q4_K may be an int8 kernel, which quantizes the activations.
            let tol = if !on { 2e-2 } else { 1e-4 };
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
///    res = false and true, across multiple shapes (including odd `out_f` tails and nonzero
///    `w_base`).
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
        infr_testkit::note_skip(&"no Vulkan device");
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
            let mut rng = Rng(rngr::Lcg64::new(17 + in_f as u64 + out_f as u64));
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
                    let mut rng = Rng(rngr::Lcg64::new(
                        31 + in_f as u64 + rows as u64 * 97 + nr as u64,
                    ));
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
            // Pin f32 so no row or override moves the route off the F32 kernels under test.
            ("gemv.kq_warp_act", "f32"),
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

/// The int8 activations `quant_q8` wrote for `rows` rows of `x`, read back from the device:
/// `(qa codes, dact scales)`, each row `in_f` codes and `in_f / 32` scales.
fn quantize_rows(be: &VulkanBackend, x: &[f32], rows: usize, in_f: usize) -> (Vec<u8>, Vec<u8>) {
    let nblk = in_f / 32;
    let xb = upload(be, bytemuck::cast_slice(x), BufferUsage::Activations);
    let qa = be.alloc(rows * in_f, BufferUsage::Activations).unwrap();
    let dact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
    let sact = be.alloc(rows * nblk * 2, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.quant_q8(
        xb.as_ref(),
        qa.as_ref(),
        dact.as_ref(),
        sact.as_ref(),
        rows,
        in_f,
    );
    rec.finish().unwrap();
    let mut qa_h = vec![0u8; rows * in_f];
    let mut da_h = vec![0u8; rows * nblk * 2];
    be.download(qa.as_ref(), &mut qa_h).unwrap();
    be.download(dact.as_ref(), &mut da_h).unwrap();
    (qa_h, da_h)
}

/// One row's activations as the kernel sees them: code times its block's scale, in f64.
fn dequant_activations(qa: &[u8], dact: &[u8]) -> Vec<f64> {
    qa.iter()
        .enumerate()
        .map(|(i, &q)| {
            let d = half::f16::from_le_bytes([dact[i / 32 * 2], dact[i / 32 * 2 + 1]]);
            f64::from(d) * f64::from(q as i8)
        })
        .collect()
}

/// GPU parity for the int8 build of the 1-warp K-quant decode GEMV
/// (`native_gemv_kq_warp.comp -DINT8`) and its multi-row MTP-verify twin:
/// 1. `linear_exp_kq_warp_i8_nr` matches an f64 host reference computed from the exact `qa`/`dact`
///    bytes `quant_q8` wrote and the dequantized weights, for Q4_K and Q6_K, NR = 2 and 4,
///    res = false and true, over shapes with an odd superblock count, an odd (and nonzero)
///    `w_base`, an `out_f` that leaves a tail workgroup, and a multi-superblock row.
/// 2. `linear_exp_kq_warp_mrow_i8_nr` (rows = 2, 4, 7) is host-correct and bit-identical, row for
///    row, to `linear_exp_kq_warp_i8_nr` on the same row's codes.
///
/// The bound is relative to the sum of the products' magnitudes: the integer dots are exact, so
/// what is left is f32 rounding of the scale products and the accumulation.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_warp_i8_gemv_and_mrow_parity() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(
        infr_testkit::gpu_env::env_config_with_tune(&[]),
    ))) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    if !be.capabilities().i8_dot {
        infr_testkit::note_skip(&"device lacks an accelerated int8 dot");
        return;
    }
    const REL: f64 = 2e-5;
    const MAX_ROWS: usize = 7;
    let mut checked = 0usize;
    // (in_f, out_f, w_base): 768 is three superblocks (odd), w_base 256 puts a Q6_K row on an odd
    // 210-byte superblock, 13 and 257 leave tails at both NR.
    let shapes = [
        (256usize, 13usize, 0usize),
        (768, 257, 256),
        (1024, 64, 256),
        (1536, 37, 256),
        (3072, 13, 0),
    ];
    for dt in [DType::Q4K, DType::Q6K] {
        for (in_f, out_f, w_base) in shapes {
            let n = w_base + in_f * out_f;
            let bank = synth(dt, n, 0x5d ^ (in_f * out_f) as u64 ^ dt as u64);
            let wq = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
            let w = upload(&be, &pad_to_u32_align(&bank), BufferUsage::Weights);
            let mut rng = Rng(rngr::Lcg64::new(23 + in_f as u64 + out_f as u64));
            let xv: Vec<f32> = (0..MAX_ROWS * in_f).map(|_| rng.f32()).collect();
            let rv: Vec<f32> = (0..out_f).map(|_| rng.f32()).collect();
            let r = upload(&be, bytemuck::cast_slice(&rv), BufferUsage::Activations);
            let nblk = in_f / 32;
            let (qa_all, da_all) = quantize_rows(&be, &xv, MAX_ROWS, in_f);
            let row_bytes = |r: usize| {
                (
                    &qa_all[r * in_f..(r + 1) * in_f],
                    &da_all[r * nblk * 2..(r + 1) * nblk * 2],
                )
            };
            let host = |row: usize, o: usize, res: bool| -> (f64, f64) {
                let (qa, da) = row_bytes(row);
                let xhat = dequant_activations(qa, da);
                let wrow = &wq[w_base + o * in_f..w_base + (o + 1) * in_f];
                let prods: Vec<f64> = wrow.iter().zip(&xhat).map(|(a, b)| *a as f64 * b).collect();
                let mag: f64 = prods.iter().map(|p| p.abs()).sum();
                let add = if res { rv[o] as f64 } else { 0.0 };
                (
                    prods.iter().sum::<f64>() + add,
                    REL * (mag + add.abs()) + 1e-6,
                )
            };

            // Decode: every row, both NR, with and without the residual.
            let mut decoded = std::collections::HashMap::new();
            for row in 0..MAX_ROWS {
                let (qa, da) = row_bytes(row);
                let qab = upload(&be, qa, BufferUsage::Activations);
                let dab = upload(&be, da, BufferUsage::Activations);
                for nr in [2usize, 4] {
                    for res in [false, true] {
                        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
                        let rec = be.recorder().unwrap();
                        rec.linear_exp_kq_warp_i8_nr(
                            dt,
                            w.as_ref(),
                            w_base,
                            qab.as_ref(),
                            dab.as_ref(),
                            res.then_some(r.as_ref()),
                            y.as_ref(),
                            in_f,
                            out_f,
                            nr,
                        );
                        rec.finish().unwrap();
                        let mut got = vec![0f32; out_f];
                        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                            .unwrap();
                        for (o, g) in got.iter().enumerate() {
                            let (want, tol) = host(row, o, res);
                            assert!(
                                (*g as f64 - want).abs() <= tol,
                                "kq_warp_i8 {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} \
                                 res {res} row {row}: out {o} got {g} want {want} (tol {tol})"
                            );
                            checked += 1;
                        }
                        if !res {
                            decoded.insert((row, nr), got);
                        }
                    }
                }
            }

            // Verify twin: host-correct, and the decode kernel's bits row for row.
            for nr in [2usize, 4] {
                for rows in [2usize, 4, 7] {
                    let qab = upload(&be, &qa_all[..rows * in_f], BufferUsage::Activations);
                    let dab = upload(&be, &da_all[..rows * nblk * 2], BufferUsage::Activations);
                    let y = be
                        .alloc(rows * out_f * 4, BufferUsage::Activations)
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    rec.linear_exp_kq_warp_mrow_i8_nr(
                        dt,
                        w.as_ref(),
                        w_base,
                        qab.as_ref(),
                        dab.as_ref(),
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
                    for row in 0..rows {
                        for o in 0..out_f {
                            let g = got[row * out_f + o];
                            let (want, tol) = host(row, o, false);
                            assert!(
                                (g as f64 - want).abs() <= tol,
                                "kq_warp_mrow_i8 {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} \
                                 rows {rows}: ({row},{o}) got {g} want {want} (tol {tol})"
                            );
                            let d = decoded[&(row, nr)][o];
                            assert_eq!(
                                g.to_bits(),
                                d.to_bits(),
                                "kq_warp_mrow_i8 {dt:?} {in_f}x{out_f} w_base {w_base} nr {nr} \
                                 rows {rows}: ({row},{o}) mrow {g} != decode {d}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
            println!("kq_warp_i8 {dt:?} {in_f}x{out_f} w_base {w_base}: OK");
        }
    }
    // The loops ran: a guard that matched nothing would pass vacuously.
    assert!(checked > 10_000, "only {checked} outputs were compared");
    println!("kq_warp_i8: {checked} outputs compared");
}

/// `gemv.kq_warp_act` through the adapter: `exp_int8` builds only the `exp_*_i8_*` kernels of the
/// 1-warp K-quant GEMV for a one-row `Linear`, the same with its residual `Add` fused, and an
/// MTP-verify batch, and the precision log files them as Int8; `f32` builds only the F32 ones and
/// files F32.
/// The kernel names are the dispatch the recorder chose, not an output comparison.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_warp_act_selects_the_kernel_family_through_the_adapter() {
    use infr_core::graph::{Graph, Op};
    use infr_core::precision::{Math, Phase};
    use infr_core::tensor::TensorDesc;
    let (m_verify, in_f, out_f) = (4usize, 512usize, 37usize);
    for act in ["exp_int8", "f32"] {
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
            ("gemv.kq_warp", "true"),
            ("gemv.kq_warp_rows", "2"),
            ("gemv.kq_warp_act", act),
            ("gemv.kq_fma", "false"),
            ("mmv_mw.decode_int8", "true"),
            ("mmv_mw.min_elems", "0"),
        ]);
        let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return;
        };
        if act == "exp_int8" && !be.capabilities().i8_dot {
            infr_testkit::note_skip(&"int8: device lacks an accelerated int8 dot");
            continue;
        }
        be.record_precision();
        be.op_phase(Phase::Decode);
        for dt in [DType::Q4K, DType::Q6K] {
            let case = infr_testkit::LinearCase::new(dt, m_verify, in_f, out_f).with_seed(0x77);
            let (w_bytes, x) = infr_testkit::case_inputs(case);
            run_linear(&be, dt, &w_bytes, &x, (m_verify, in_f, out_f), true);
            run_linear(&be, dt, &w_bytes, &x[..in_f], (1, in_f, out_f), false);
            // `Linear` then `Add` of its output: the fused residual build.
            let mut g = Graph::new();
            let xid = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
            let wid = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
            let rid = g.input(TensorDesc::new(vec![1, out_f], DType::F32));
            let lin = g.internal(TensorDesc::new(vec![1, out_f], DType::F32));
            let out = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
            g.push(Op::Linear {
                x: xid,
                weight: wid,
                dst: lin,
                m: 1,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            g.push(Op::Add {
                a: rid,
                b: lin,
                dst: out,
                n: out_f as u32,
            });
            infr_testkit::run_graph(
                &be,
                &g,
                &[
                    (xid, infr_testkit::f32_bytes(&x[..in_f])),
                    (wid, w_bytes.clone()),
                    (rid, infr_testkit::f32_bytes(&vec![0.5; out_f])),
                ],
                out,
                out_f,
            );
        }
        // The experimental int8 builds carry an `exp_` prefix on top of the
        // family name, so the family test strips it first.
        let is_kq_warp = |n: &str| {
            n.strip_prefix("exp_")
                .unwrap_or(n)
                .starts_with("native_gemv_kq_warp")
        };
        let built: Vec<&str> = be
            .built_kernel_names()
            .into_iter()
            .filter(|n| is_kq_warp(n))
            .collect();
        let is_i8 = |n: &str| n.contains("_i8_");
        let want: Vec<&str> = if act == "exp_int8" {
            vec![
                "exp_native_gemv_kq_warp_i8_q4k",
                "exp_native_gemv_kq_warp_i8_q4k_res",
                "exp_native_gemv_kq_warp_mrow_i8_q4k",
                "exp_native_gemv_kq_warp_i8_q6k",
                "exp_native_gemv_kq_warp_i8_q6k_res",
                "exp_native_gemv_kq_warp_mrow_i8_q6k",
            ]
        } else {
            vec![
                "native_gemv_kq_warp_q4k",
                "native_gemv_kq_warp_q4k_res",
                "native_gemv_kq_warp_mrow_q4k",
                "native_gemv_kq_warp_q6k",
                "native_gemv_kq_warp_q6k_res",
                "native_gemv_kq_warp_mrow_q6k",
            ]
        };
        for n in &want {
            assert!(
                built.contains(n),
                "gemv.kq_warp_act={act}: no {n} in {built:?}"
            );
        }
        assert!(
            built.iter().all(|n| is_i8(n) == (act == "exp_int8")),
            "gemv.kq_warp_act={act}: built the other family too: {built:?}"
        );
        let report = be.precision();
        let math = |m: &Math| m.to_string();
        let kq: Vec<(String, &str)> = report
            .decode
            .kernels
            .iter()
            .filter(|(_, _, k)| is_kq_warp(k))
            .map(|(_, m, k)| (math(m), *k))
            .collect();
        for n in &want {
            assert!(
                kq.iter().any(|(_, k)| k == n),
                "gemv.kq_warp_act={act}: {n} was not filed as dispatched: {kq:?}"
            );
        }
        let want_math = if act == "exp_int8" { "Int8/b32" } else { "F32" };
        for (m, k) in &kq {
            assert_eq!(m, want_math, "gemv.kq_warp_act={act}: {k} declared {m}");
        }
        println!("gemv.kq_warp_act={act}: built {built:?}, filed {kq:?}");
    }
}
