#![cfg(not(target_os = "macos"))]
//! Decode (m=1) bandwidth of the float-weight GEMVs at Gemma 4 E4B's per-layer shapes.
//! The bandwidths are taken only under `INFR_MEASURE=1`; the parity tests run either way.
//! Run: INFR_MEASURE=1 cargo test -p infr-vulkan --release --test float_gemv_bw -- --ignored --nocapture
use infr_core::DType;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::{Recorder, VulkanBackend};
use std::fmt::Write as _;

const N_W: usize = 8;
const REPS: usize = 64;

/// Best-of-three weight bandwidth in GB/s of `reps` ops of what `f` records, cycling through `ws`,
/// in the host window (recording and submission included, as the device pages were recorded with).
/// The runner cuts the ops into segments by measured GPU time; one untimed run first keeps
/// pipeline creation and first-touch costs out of its probe.
fn bench(
    be: &VulkanBackend,
    wbytes: usize,
    ws: &[Box<dyn Buffer>],
    reps: usize,
    f: impl Fn(&Recorder<'_>, &dyn Buffer),
) -> f64 {
    let run = || {
        infr_vulkan::bench::run(be, reps, |rec, k| {
            f(rec, ws[k % ws.len()].as_ref());
            Ok(())
        })
        .unwrap()
    };
    run();
    let best = infr_testkit::bench::best_of(3, || run().host_per_op());
    infr_testkit::bench::gbps(wbytes, best)
}

/// The largest `|got - want| / (|want| + 1e-3)`, NaN where any output is.
fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / (b.abs() + 1e-3))
        .fold(0f32, infr_testkit::nan_max)
}

#[test]
fn a_nan_output_is_the_worst_relative_error() {
    assert!(max_rel(&[1.0, f32::NAN, 2.0], &[1.0, 1.0, 2.0]).is_nan());
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn float_gemv_bw() {
    let be = VulkanBackend::new().unwrap();
    // The `linear_f32_mo` compare runs either way, on the first weight bank alone when not
    // measuring. The BF16 shape is timed and nothing else.
    let measure = infr_testkit::measure_requested();
    let n_w = if measure { N_W } else { 1 };
    for (label, dt, in_f, out_f) in [
        ("inp_gate", DType::F32, 2560, 256),
        ("proj", DType::F32, 256, 2560),
        ("per_layer_model_proj", DType::Bf16, 2560, 10752),
    ] {
        if dt != DType::F32 && !measure {
            continue;
        }
        let eb = if dt == DType::F32 { 4 } else { 2 };
        let wbytes = in_f * out_f * eb;
        let ws: Vec<_> = (0..n_w)
            .map(|i| {
                let b = be.alloc(wbytes, BufferUsage::Weights).unwrap();
                let bytes: Vec<u8> = (0..wbytes).map(|j| ((j * 7 + i) % 61) as u8).collect();
                be.upload(b.as_ref(), &bytes).unwrap();
                b
            })
            .collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.01).sin()).collect();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let mut line = format!("{label:22} {dt:?} {in_f}x{out_f} [{} KiB]:", wbytes >> 10);
        if dt == DType::F32 {
            if measure {
                let g = bench(&be, wbytes, &ws, REPS, |rec, w| {
                    rec.linear_f32(w, x.as_ref(), y.as_ref(), 1, in_f, out_f)
                });
                let _ = write!(line, "  linear_f32 {g:5.0} GB/s |");
            }
            let want = {
                let rec = be.recorder().unwrap();
                rec.linear_f32(ws[0].as_ref(), x.as_ref(), y.as_ref(), 1, in_f, out_f);
                rec.finish().unwrap();
                let mut v = vec![0f32; out_f];
                be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut v))
                    .unwrap();
                v
            };
            for lg in 4..=8u32 {
                let addr = |w: &dyn Buffer| w.device_addr().unwrap();
                let rec = be.recorder().unwrap();
                rec.linear_f32_mo_at(
                    addr(ws[0].as_ref()),
                    x.as_ref(),
                    y.as_ref(),
                    in_f,
                    out_f,
                    lg,
                );
                rec.finish().unwrap();
                let mut got = vec![0f32; out_f];
                be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
                    .unwrap();
                let maxrel = max_rel(&got, &want);
                assert!(maxrel < 1e-3, "{label} tpo 2^{lg}: maxrel {maxrel}");
                if measure {
                    let g = bench(&be, wbytes, &ws, REPS, |rec, w| {
                        rec.linear_f32_mo_at(addr(w), x.as_ref(), y.as_ref(), in_f, out_f, lg)
                    });
                    let _ = write!(line, "  mo{} {g:4.0}", 1 << lg);
                }
            }
        } else {
            let g = bench(&be, wbytes, &ws, REPS, |rec, w| {
                rec.linear_native(dt, w, 0, x.as_ref(), y.as_ref(), 1, in_f, out_f)
            });
            let _ = write!(line, "  linear_native {g:5.0} GB/s");
            let g = bench(&be, wbytes, &ws, REPS, |rec, w| {
                rec.linear_bf16(w, x.as_ref(), y.as_ref(), 1, in_f, out_f)
            });
            let _ = write!(line, "  linear_bf16 {g:5.0} GB/s");
        }
        if measure {
            println!("{line}");
        }
    }
}

fn host_gemv(w: &[f32], x: &[f32], in_f: usize, out_f: usize) -> Vec<f32> {
    (0..out_f)
        .map(|o| {
            w[o * in_f..(o + 1) * in_f]
                .iter()
                .zip(x)
                .map(|(a, b)| *a as f64 * *b as f64)
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemv_decode_parity() {
    let be = VulkanBackend::new().unwrap();
    let mut rng = rngr::Lcg32::new(0x51);
    let mut rnd = move || ((rng.next_u32() >> 8) as f32 / (1 << 24) as f32) - 0.5;
    // (dtype, in_f, out_f, w_base): Gemma's shapes, an in_f%4 fallback, a bf16 slice offset, and a
    // bf16 output count past the 1-D group limit.
    for (dt, in_f, out_f, w_base) in [
        (DType::F32, 2560, 256, 0),
        (DType::F32, 256, 2560, 0),
        (DType::F32, 18, 40, 0),
        (DType::Bf16, 2560, 10752, 0),
        (DType::Bf16, 256, 300, 512),
        (DType::Bf16, 64, 70_000, 0),
    ] {
        let n = w_base + in_f * out_f;
        let wf: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let (bytes, wq): (Vec<u8>, Vec<f32>) = if dt == DType::F32 {
            (bytemuck::cast_slice(&wf).to_vec(), wf.clone())
        } else {
            let h: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let q = h
                .iter()
                .map(|b| f32::from_bits((*b as u32) << 16))
                .collect();
            (bytemuck::cast_slice(&h).to_vec(), q)
        };
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        if dt == DType::F32 {
            rec.linear_f32(w.as_ref(), x.as_ref(), y.as_ref(), 1, in_f, out_f);
        } else {
            rec.linear_native(
                dt,
                w.as_ref(),
                w_base,
                x.as_ref(),
                y.as_ref(),
                1,
                in_f,
                out_f,
            );
        }
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq[w_base..], &xv, in_f, out_f);
        for (o, (g, e)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                "{dt:?} {in_f}x{out_f} w_base {w_base}: out {o} got {g} want {e}"
            );
        }
        println!("{dt:?} {in_f}x{out_f} w_base {w_base}: OK");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn bf16_gemv_qwen3_bw() {
    if infr_testkit::measurement_only() {
        return;
    }
    let be = VulkanBackend::new().unwrap();
    for (label, in_f, out_f) in [
        ("kv_proj", 2048, 1024),
        ("qo_proj", 2048, 2048),
        ("gate_up", 2048, 6144),
        ("down_proj", 6144, 2048),
        ("lm_head", 2048, 151_936),
    ] {
        let wbytes = in_f * out_f * 2;
        let n_w = if wbytes > 128 * 1024 * 1024 { 2 } else { N_W };
        let ws: Vec<_> = (0..n_w)
            .map(|i| {
                let b = be.alloc(wbytes, BufferUsage::Weights).unwrap();
                let bytes: Vec<u8> = (0..wbytes).map(|j| ((j * 7 + i) % 61) as u8).collect();
                be.upload(b.as_ref(), &bytes).unwrap();
                b
            })
            .collect();
        let x = be.alloc(4 * in_f * 4, BufferUsage::Activations).unwrap();
        let xv: Vec<f32> = (0..4 * in_f).map(|i| (i as f32 * 0.01).sin()).collect();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let r = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let y = be.alloc(4 * out_f * 4, BufferUsage::Activations).unwrap();
        let reps = if wbytes > 128 * 1024 * 1024 { 8 } else { REPS };
        let bench_n = |f: &dyn Fn(&Recorder<'_>, &dyn Buffer)| bench(&be, wbytes, &ws, reps, f);
        let g_plain = bench_n(&|rec, w| {
            rec.linear_native(DType::Bf16, w, 0, x.as_ref(), y.as_ref(), 1, in_f, out_f)
        });
        let g_res = bench_n(&|rec, w| {
            let addr = w.device_addr().unwrap();
            rec.linear_add_native_at(
                DType::Bf16,
                addr,
                x.as_ref(),
                r.as_ref(),
                y.as_ref(),
                1,
                in_f,
                out_f,
            )
        });
        let g_lin = bench_n(&|rec, w| rec.linear_bf16(w, x.as_ref(), y.as_ref(), 1, in_f, out_f));
        let g_mrow4 = if out_f <= 8192 {
            bench_n(&|rec, w| {
                rec.linear_native_mrow(
                    DType::Bf16,
                    w,
                    0,
                    x.as_ref(),
                    None,
                    y.as_ref(),
                    4,
                    in_f,
                    out_f,
                )
            })
        } else {
            0.0
        };
        println!(
            "{label:10} {in_f:4}x{out_f:<6} [{:6} KiB]: plain {g_plain:5.0}  res {g_res:5.0}  lin {g_lin:5.0}  mrow4 {g_mrow4:5.0} GB/s",
            wbytes >> 10
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn bf16_gemv_decode_and_mrow_parity() {
    let be = VulkanBackend::new().unwrap();
    let mut rng = rngr::Lcg32::new(0x91);
    let mut rnd = move || ((rng.next_u32() >> 8) as f32 / (1 << 24) as f32) - 0.5;
    let make_bf16 = |n: usize, rnd: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<f32>) {
        let h: Vec<u16> = (0..n).map(|_| (rnd().to_bits() >> 16) as u16).collect();
        let q: Vec<f32> = h
            .iter()
            .map(|b| f32::from_bits((*b as u32) << 16))
            .collect();
        (bytemuck::cast_slice(&h).to_vec(), q)
    };

    // 1. Plain decode (m=1) via native_bf16: normal, mixed unrolled+tail (1536 = 1024+512),
    // large out_f (lm_head), odd w_base.
    for (in_f, out_f, w_base) in [
        (2048, 2048, 0),
        (1536, 64, 0),
        (256, 300, 3),
        (256, 300, 513),
        (64, 151_936, 0),
    ] {
        let (bytes, wq) = make_bf16(w_base + in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native(
            DType::Bf16,
            w.as_ref(),
            w_base,
            x.as_ref(),
            y.as_ref(),
            1,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq[w_base..], &xv, in_f, out_f);
        for (o, (g, e)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                "native_bf16 {in_f}x{out_f} w_base {w_base}: out {o} got {g} want {e}"
            );
        }
        println!("native_bf16 {in_f}x{out_f} w_base {w_base}: OK");
    }

    // 2. Fused residual decode (m=1) via native_bf16_res (incl. mixed unrolled+tail 1536).
    for (in_f, out_f) in [(2048, 2048), (1536, 64), (6144, 2048), (64, 70_000)] {
        let (bytes, wq) = make_bf16(in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let rv: Vec<f32> = (0..out_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        let r = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        be.upload(r.as_ref(), bytemuck::cast_slice(&rv)).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_add_native_at(
            DType::Bf16,
            w.device_addr().unwrap(),
            x.as_ref(),
            r.as_ref(),
            y.as_ref(),
            1,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq, &xv, in_f, out_f);
        for (o, ((g, e), res)) in got.iter().zip(&want).zip(&rv).enumerate() {
            let exp = e + res;
            assert!(
                (g - exp).abs() <= 1e-4 + 1e-4 * exp.abs(),
                "native_bf16_res {in_f}x{out_f}: out {o} got {g} want {exp}"
            );
        }
        println!("native_bf16_res {in_f}x{out_f}: OK");
    }

    // 3. native_gemv_bf16_anyk: aligned (in_f % 8 == 0, incl. mixed unrolled+tail 1536) AND odd
    // in_f fallback.
    for (in_f, out_f) in [(256, 300), (1536, 64), (19, 37), (131, 65)] {
        let (bytes, wq) = make_bf16(in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_bf16(w.as_ref(), x.as_ref(), y.as_ref(), 1, in_f, out_f);
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq, &xv, in_f, out_f);
        for (o, (g, e)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                "linear_bf16 {in_f}x{out_f}: out {o} got {g} want {e}"
            );
        }
        println!("linear_bf16 {in_f}x{out_f}: OK");
    }

    // 4. Multi-row (m = 2, 4, 8) via native_mrow_bf16 (even, mixed unrolled+tail, and odd w_base).
    for (rows, in_f, out_f, w_base) in [
        (2, 2048, 2048, 0),
        (4, 2048, 2048, 0),
        (4, 1536, 64, 0),
        (8, 256, 300, 0),
        (4, 256, 300, 3),
    ] {
        let (bytes, wq) = make_bf16(w_base + in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..rows * in_f).map(|_| rnd()).collect();
        let x = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native_mrow(
            DType::Bf16,
            w.as_ref(),
            w_base,
            x.as_ref(),
            None,
            y.as_ref(),
            rows,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; rows * out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for r in 0..rows {
            let want = host_gemv(&wq[w_base..], &xv[r * in_f..(r + 1) * in_f], in_f, out_f);
            for (o, (g, e)) in got[r * out_f..(r + 1) * out_f]
                .iter()
                .zip(&want)
                .enumerate()
            {
                assert!(
                    (g - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                    "native_mrow_bf16 m={rows} {in_f}x{out_f} w_base {w_base}: row {r} out {o} got {g} want {e}"
                );
            }
        }
        println!("native_mrow_bf16 m={rows} {in_f}x{out_f} w_base {w_base}: OK");
    }
}

/// Shared parity harness for `native_gemv_bf16.comp` opt-in variants (`gemv.bf16_dot` and
/// `gemv.subgroup_rotate`): exercises plain decode (`linear_native`), fused residual
/// (`linear_add_native_at`), and multi-row (`linear_native_mrow`) including mixed unrolled+tail
/// K=1536 and odd `w_base`.
fn check_bf16_gemv_variant(be: &VulkanBackend, label: &str, abs_tol: f32, rel_tol: f32) {
    let mut rng = rngr::Lcg32::new(0x91);
    let mut rnd = move || ((rng.next_u32() >> 8) as f32 / (1 << 24) as f32) - 0.5;
    let make_bf16 = |n: usize, rnd: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<f32>) {
        let h: Vec<u16> = (0..n).map(|_| (rnd().to_bits() >> 16) as u16).collect();
        let q: Vec<f32> = h
            .iter()
            .map(|b| f32::from_bits((*b as u32) << 16))
            .collect();
        (bytemuck::cast_slice(&h).to_vec(), q)
    };

    // 1. Plain decode (m=1): aligned, mixed unrolled+tail (1536), 4-byte-aligned non-8-byte
    //    w_base=2, and odd w_base.
    for (in_f, out_f, w_base) in [
        (2048, 2048, 0),
        (1536, 64, 0),
        (256, 300, 2),
        (256, 300, 3),
        (256, 300, 513),
    ] {
        let (bytes, wq) = make_bf16(w_base + in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native(
            DType::Bf16,
            w.as_ref(),
            w_base,
            x.as_ref(),
            y.as_ref(),
            1,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq[w_base..], &xv, in_f, out_f);
        let mut max_err = 0.0f32;
        for (o, (g, e)) in got.iter().zip(&want).enumerate() {
            let err = (g - e).abs();
            max_err = max_err.max(err);
            assert!(
                err <= abs_tol + rel_tol * e.abs(),
                "{label} decode {in_f}x{out_f} w_base {w_base}: out {o} got {g} want {e} (err {err:.3e})"
            );
        }
        println!("{label} decode {in_f}x{out_f} w_base {w_base}: OK (max_abs_err={max_err:.3e})");
    }

    // 2. Fused residual decode (m=1).
    for (in_f, out_f) in [(2048, 2048), (1536, 64)] {
        let (bytes, wq) = make_bf16(in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..in_f).map(|_| rnd()).collect();
        let rv: Vec<f32> = (0..out_f).map(|_| rnd()).collect();
        let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
        let r = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        be.upload(r.as_ref(), bytemuck::cast_slice(&rv)).unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_add_native_at(
            DType::Bf16,
            w.device_addr().unwrap(),
            x.as_ref(),
            r.as_ref(),
            y.as_ref(),
            1,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_gemv(&wq, &xv, in_f, out_f);
        let mut max_err = 0.0f32;
        for (o, ((g, e), res)) in got.iter().zip(&want).zip(&rv).enumerate() {
            let exp = e + res;
            let err = (g - exp).abs();
            max_err = max_err.max(err);
            assert!(
                err <= abs_tol + rel_tol * exp.abs(),
                "{label} res {in_f}x{out_f}: out {o} got {g} want {exp} (err {err:.3e})"
            );
        }
        println!("{label} res {in_f}x{out_f}: OK (max_abs_err={max_err:.3e})");
    }

    // 3. Multi-row (m = 2, 4, 8): aligned, mixed unrolled+tail, w_base=2, and odd w_base.
    for (rows, in_f, out_f, w_base) in [
        (2, 2048, 2048, 0),
        (4, 1536, 64, 0),
        (8, 256, 300, 0),
        (4, 256, 300, 2),
        (4, 256, 300, 3),
    ] {
        let (bytes, wq) = make_bf16(w_base + in_f * out_f, &mut rnd);
        let w = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        let xv: Vec<f32> = (0..rows * in_f).map(|_| rnd()).collect();
        let x = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
        let y = be
            .alloc(rows * out_f * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.linear_native_mrow(
            DType::Bf16,
            w.as_ref(),
            w_base,
            x.as_ref(),
            None,
            y.as_ref(),
            rows,
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; rows * out_f];
        be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let mut max_err = 0.0f32;
        for r in 0..rows {
            let want = host_gemv(&wq[w_base..], &xv[r * in_f..(r + 1) * in_f], in_f, out_f);
            for (o, (g, e)) in got[r * out_f..(r + 1) * out_f]
                .iter()
                .zip(&want)
                .enumerate()
            {
                let err = (g - e).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= abs_tol + rel_tol * e.abs(),
                    "{label} mrow m={rows} {in_f}x{out_f} w_base {w_base}: row {r} out {o} got {g} want {e} (err {err:.3e})"
                );
            }
        }
        println!(
            "{label} mrow m={rows} {in_f}x{out_f} w_base {w_base}: OK (max_abs_err={max_err:.3e})"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_KHR_shader_bfloat16 (shaderBFloat16Type + shaderBFloat16DotProduct)"]
fn bf16_gemv_bf16_dot_matches_reference() {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemv.bf16_dot", "true"),
        ("gemv.subgroup_rotate", "false"),
    ]);
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    let caps = be.capabilities();
    if !(caps.f16 && caps.bf16 && caps.bf16_dot) {
        infr_testkit::note_skip(&format_args!(
            "{} lacks f16({})/bf16({})/bf16_dot({})",
            caps.name, caps.f16, caps.bf16, caps.bf16_dot
        ));
        return;
    }
    // `dot(bf16vec4, bf16vec4)` rounds activations to bf16 and computes each 4-element dot in
    // bfloat16 (7 mantissa bits) before accumulating in f32, so allow bf16-precision tolerance.
    check_bf16_gemv_variant(&be, "native_bf16_dot", 8e-2, 2e-2);
}

#[test]
#[ignore = "requires a Vulkan GPU with VK_KHR_shader_subgroup_rotate"]
fn bf16_gemv_subgroup_rotate_matches_reference() {
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
        ("gemv.bf16_dot", "false"),
        ("gemv.subgroup_rotate", "true"),
    ]);
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };
    let caps = be.capabilities();
    if !caps.subgroup_rotate {
        infr_testkit::note_skip(&format_args!("{} lacks subgroup_rotate", caps.name));
        return;
    }
    // Same f32 multiply-add as native_bf16; only the subgroup reduction tree changes.
    check_bf16_gemv_variant(&be, "native_bf16_sgrot", 1e-4, 1e-4);
}
