//! The many-loads-in-flight decode GEMV (`mrow_gemv.comp`) against the production decode GEMV
//! (`linear_native`) at Gemma 4 26B-A4B's decode shapes (Q4_0 projections and experts, a slice of
//! the Q8_0 vocabulary head): same output on random blocks, and the bandwidth of each. Weights
//! rotate through enough distinct buffers that each dispatch reads from DRAM.
//!
//!   cargo test -p infr-vulkan --release --test adreno_mrow_gemv -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;
use std::time::Instant;

/// `rows` rows of random `dt` blocks (Q4_0 or Q8_0) with finite scales near 0.06.
fn random_blocks(dt: DType, rows: usize, in_f: usize, seed: u64) -> Vec<u8> {
    let block_bytes = infr_gguf::block_layout(dt).1;
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as u32
    };
    let mut out = Vec::with_capacity(rows * in_f / 32 * block_bytes);
    for _ in 0..rows * in_f / 32 {
        let scale: u16 = 0x2C00 | (next() & 0x3FF) as u16;
        out.extend_from_slice(&scale.to_le_bytes());
        out.extend((0..block_bytes - 2).map(|_| next() as u8));
    }
    out
}

/// The same blocks split for `mrow_gemv_soa.comp`: every block's quants back to back, then (at the
/// returned byte offset, 16-aligned) every block's f16 scale.
fn split_blocks(dt: DType, aos: &[u8]) -> (Vec<u8>, usize) {
    let bb = infr_gguf::block_layout(dt).1;
    let n = aos.len() / bb;
    let qb = bb - 2;
    let s_off = (n * qb).next_multiple_of(16);
    let mut out = vec![0u8; s_off + n * 2];
    for (i, blk) in aos.chunks_exact(bb).enumerate() {
        out[i * qb..(i + 1) * qb].copy_from_slice(&blk[2..]);
        out[s_off + i * 2..s_off + i * 2 + 2].copy_from_slice(&blk[..2]);
    }
    (out, s_off)
}

fn read_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; b.len_bytes()];
    be.download(b, &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, f32>(&bytes)[..n].to_vec()
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn adreno_mrow_gemv() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    println!("device: {}", be.capabilities().name);
    let shapes: [(&str, usize, usize, DType); 7] = [
        ("q         ", 2816, 4096, DType::Q4_0),
        ("o         ", 4096, 2816, DType::Q4_0),
        ("sh gate_up", 2816, 4224, DType::Q4_0),
        ("sh down   ", 2112, 2816, DType::Q4_0),
        ("expert gu ", 2816, 1408, DType::Q4_0),
        ("expert dn ", 704, 2816, DType::Q4_0),
        ("head q8   ", 2816, 32768, DType::Q8_0),
    ];
    let xs: Vec<f32> = (0..4096).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.002).collect();
    let x = be.alloc(4096 * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let y_ref = be.alloc(32768 * 4, BufferUsage::Activations).unwrap();
    let y = be.alloc(32768 * 4, BufferUsage::Activations).unwrap();
    for (name, in_f, out_f, dt) in shapes {
        let wb = out_f * in_f / 32 * infr_gguf::block_layout(dt).1;
        let copies = (64_000_000 / wb).clamp(2, 32);
        let ws: Vec<Box<dyn Buffer>> = (0..copies)
            .map(|c| {
                let b = be.alloc(wb, BufferUsage::Weights).unwrap();
                be.upload(b.as_ref(), &random_blocks(dt, out_f, in_f, c as u64 + 1)).unwrap();
                b
            })
            .collect();
        let addr = |i: usize| ws[i % copies].device_addr().expect("BDA weight");
        let reps = copies * 2;
        let time = |record: &dyn Fn(&infr_vulkan::Recorder<'_>, usize)| {
            let rec = be.recorder().unwrap();
            record(&rec, 0);
            rec.finish().unwrap();
            let mut best = f64::MAX;
            for _ in 0..3 {
                let rec = be.recorder().unwrap();
                for i in 0..reps {
                    record(&rec, i);
                }
                let t = Instant::now();
                rec.finish().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            best
        };
        let report = |label: &str, best: f64, rel_err: f32| {
            println!(
                "{name} {in_f:5}x{out_f:5} {label:7}: {:7.1} us {:6.1} GB/s  max|dy|/max|y| {rel_err:.1e}",
                best / reps as f64 * 1e6,
                (wb * reps) as f64 / best / 1e9
            );
        };
        let t_ref = time(&|rec, i| {
            rec.linear_native(dt, ws[i % copies].as_ref(), 0, x.as_ref(), y_ref.as_ref(), 1, in_f, out_f)
        });
        let rec = be.recorder().unwrap();
        rec.linear_native(dt, ws[0].as_ref(), 0, x.as_ref(), y_ref.as_ref(), 1, in_f, out_f);
        rec.finish().unwrap();
        let want = read_f32(&be, y_ref.as_ref(), out_f);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        report("native", t_ref, 0.0);
        let best =
            time(&|rec, i| rec.mrow_gemv_at(dt, addr(i), 0, x.as_ref(), y.as_ref(), in_f, out_f));
        let rec = be.recorder().unwrap();
        rec.mrow_gemv_at(dt, addr(0), 0, x.as_ref(), y.as_ref(), in_f, out_f);
        rec.finish().unwrap();
        let got = read_f32(&be, y.as_ref(), out_f);
        let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        report("mrow", best, err / scale);
        assert!(err / scale < 1e-5, "{name}: mrow_gemv differs from linear_native");

        let mut s_off = 0;
        let soa: Vec<Box<dyn Buffer>> = (0..copies)
            .map(|c| {
                let (bytes, off) = split_blocks(dt, &random_blocks(dt, out_f, in_f, c as u64 + 1));
                s_off = off;
                let b = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
                be.upload(b.as_ref(), &bytes).unwrap();
                b
            })
            .collect();
        let qa = |i: usize| soa[i % copies].device_addr().expect("BDA weight");
        let best = time(&|rec, i| {
            rec.mrow_gemv_soa_at(dt, qa(i), qa(i) + s_off as u64, x.as_ref(), y.as_ref(), in_f, out_f)
        });
        let rec = be.recorder().unwrap();
        rec.mrow_gemv_soa_at(dt, qa(0), qa(0) + s_off as u64, x.as_ref(), y.as_ref(), in_f, out_f);
        rec.finish().unwrap();
        let got = read_f32(&be, y.as_ref(), out_f);
        let err = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        report("soa", best, err / scale);
        assert!(err / scale < 1e-5, "{name}: mrow_gemv_soa differs from linear_native");
    }
}
