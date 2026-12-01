//! Split-layout Q4_0 dense weights (`linear::split_blocks`) against the GGUF layout at Gemma 4
//! 26B-A4B's dense shapes: the decode GEMV (plain and with the residual) and the dp4a prefill
//! GEMM must give the same bits from the same blocks, including at a fused-weight offset.
//!
//!   cargo test -p infr-vulkan --release --test adreno_split_dense -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

fn random_q4_0(n_blocks: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::with_capacity(n_blocks * 18);
    for _ in 0..n_blocks {
        let scale: u16 = 0x2C00 | (next() & 0x3FF) as u16;
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend((0..16).map(|_| next() as u8));
    }
    out
}

fn read_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; b.len_bytes()];
    be.download(b, &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes)[..n].to_vec()
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn adreno_split_dense() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    // (name, in_f, out_f, rows before the component in a fused buffer, rows after it)
    let shapes = [
        ("q         ", 2816usize, 4096usize, 0usize, 2048usize),
        ("k (fused) ", 2816, 1024, 4096, 1024),
        ("o         ", 4096, 2816, 0, 0),
        ("sh down   ", 2112, 2816, 0, 0),
    ];
    let m: usize = 47;
    let mpad = m.div_ceil(64) * 64;
    let mut failures = 0;
    for (name, in_f, out_f, before, after) in shapes {
        let total_rows = before + out_f + after;
        let aos = random_q4_0(total_rows * in_f / 32, in_f as u64);
        let w_aos = be.alloc(aos.len(), BufferUsage::Weights).unwrap();
        be.upload(w_aos.as_ref(), &aos).unwrap();
        let w_split = be.alloc(aos.len(), BufferUsage::Weights).unwrap();
        be.upload(w_split.as_ref(), &infr_vulkan::linear::split_blocks(DType::Q4_0, &aos).unwrap())
            .unwrap();
        be.mark_split_weight(w_split.as_ref(), DType::Q4_0).unwrap();
        let n_blocks = aos.len() / 18;
        let w_off = before * in_f;
        let first = (w_off / 32) as u64;
        let base = w_split.device_addr().unwrap();
        let (q, s) = (base + first * 16, base + n_blocks as u64 * 16 + first * 2);

        let xs: Vec<f32> = (0..mpad * in_f).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.002).collect();
        let x = be.alloc(xs.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
        let res: Vec<f32> = (0..out_f).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        let rb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        be.upload(rb.as_ref(), bytemuck::cast_slice(&res)).unwrap();
        let ya = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let ys = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let yr = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

        let qa = be.alloc(mpad * in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(mpad * in_f / 32 * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(mpad * in_f / 32 * 2, BufferUsage::Activations).unwrap();
        let ca = be.alloc(mpad * out_f * 4, BufferUsage::Activations).unwrap();
        let cs = be.alloc(mpad * out_f * 4, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.mrow_gemv_at(DType::Q4_0, w_aos.device_addr().unwrap(), w_off, x.as_ref(), ya.as_ref(), in_f, out_f);
        rec.mrow_gemv_soa_at(DType::Q4_0, q, s, x.as_ref(), ys.as_ref(), in_f, out_f);
        rec.mrow_gemv_soa_res_at(DType::Q4_0, q, s, x.as_ref(), rb.as_ref(), yr.as_ref(), in_f, out_f);
        rec.quant_q8(x.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, in_f);
        rec.matmul_mmq_at(
            DType::Q4_0, qa.as_ref(), dact.as_ref(), sact.as_ref(), w_aos.device_addr().unwrap(),
            w_off, ca.as_ref(), m, in_f, out_f,
        );
        rec.matmul_mmq_q4_0_split_at(
            qa.as_ref(), dact.as_ref(), base, w_off, (n_blocks * 16) as u32, cs.as_ref(), m, in_f, out_f,
        );
        rec.finish().unwrap();

        let (a, b) = (read_f32(&be, ya.as_ref(), out_f), read_f32(&be, ys.as_ref(), out_f));
        let gemv = differing(&b, &a);
        let want_res: Vec<f32> = res.iter().zip(&a).map(|(r, y)| r + y).collect();
        let resd = differing(&read_f32(&be, yr.as_ref(), out_f), &want_res);
        let gemm = differing(&read_f32(&be, cs.as_ref(), m * out_f), &read_f32(&be, ca.as_ref(), m * out_f));
        println!(
            "{name} {in_f}x{out_f} w_off {w_off}: gemv {gemv}/{out_f} differ, gemv+res {resd}/{out_f}, \
             gemm m={m} {gemm}/{} differ",
            m * out_f
        );
        failures += gemv + resd + gemm;

        // The prompt-rows GEMV: each row against the one-row kernel on that row alone.
        let ym = be.alloc(mpad * out_f * 4, BufferUsage::Activations).unwrap();
        let mut mt_differ = [0usize; 2];
        for (ti, tokens) in [4usize, 8].into_iter().enumerate() {
            let rec = be.recorder().unwrap();
            rec.mrow_gemv_soa_rows_at(q, s, x.as_ref(), ym.as_ref(), m, in_f, out_f, tokens);
            rec.finish().unwrap();
            let all = read_f32(&be, ym.as_ref(), m * out_f);
            for row in [0usize, 5, 13, m - 1] {
                let xr = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
                be.upload(xr.as_ref(), bytemuck::cast_slice(&xs[row * in_f..(row + 1) * in_f])).unwrap();
                let rec = be.recorder().unwrap();
                rec.mrow_gemv_soa_at(DType::Q4_0, q, s, xr.as_ref(), ys.as_ref(), in_f, out_f);
                rec.finish().unwrap();
                mt_differ[ti] += differing(&all[row * out_f..(row + 1) * out_f], &read_f32(&be, ys.as_ref(), out_f));
            }
        }
        println!("{name} rows gemv mt4 {} / mt8 {} differ (rows 0 5 13 {})", mt_differ[0], mt_differ[1], m - 1);
        failures += mt_differ[0] + mt_differ[1];
        for tm in [14usize, m] {
            let time = |tokens: usize| {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let rec = be.recorder().unwrap();
                    for _ in 0..10 {
                        rec.mrow_gemv_soa_rows_at(q, s, x.as_ref(), ym.as_ref(), tm, in_f, out_f, tokens);
                    }
                    let t = std::time::Instant::now();
                    rec.finish().unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                best / 10.0 * 1e6
            };
            println!("{name} rows gemv m={tm}: mt4 {:7.1} us  mt8 {:7.1} us", time(4), time(8));
        }

        // Prefill GEMM time, GGUF layout vs split, at the long-prompt m and at a short prompt's.
        for tm in [m, 14usize] {
            let time = |split: bool| {
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let rec = be.recorder().unwrap();
                    for _ in 0..10 {
                        if split {
                            rec.matmul_mmq_q4_0_split_at(
                                qa.as_ref(), dact.as_ref(), base, w_off, (n_blocks * 16) as u32,
                                cs.as_ref(), tm, in_f, out_f,
                            );
                        } else {
                            rec.matmul_mmq_at(
                                DType::Q4_0, qa.as_ref(), dact.as_ref(), sact.as_ref(),
                                w_aos.device_addr().unwrap(), w_off, ca.as_ref(), tm, in_f, out_f,
                            );
                        }
                    }
                    let t = std::time::Instant::now();
                    rec.finish().unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                best / 10.0 * 1e6
            };
            let (ta, ts) = (time(false), time(true));
            println!("{name} gemm m={tm}: gguf {ta:7.1} us  split {ts:7.1} us");
        }
    }
    assert_eq!(failures, 0, "split-layout kernels differ from the GGUF-layout ones");
}
