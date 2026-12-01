//! Decode GEMV bandwidth at Gemma 4 26B-A4B's real shapes, against the device's streaming-read
//! ceiling (`bw_scan`), on an integrated GPU: every submit stays short (a few ms) so the hang
//! watchdog never fires. Weights rotate through enough distinct buffers that each dispatch reads
//! from DRAM, not from a cache.
//!
//! GB/s counts weight bytes only. Run:
//!   cargo test -p infr-vulkan --release --test adreno_gemv_bw -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;
use std::time::Instant;

/// Bytes of `n` weights in `dt` (block formats only).
fn weight_bytes(dt: DType, n: usize) -> usize {
    let (blk, bytes) = infr_gguf::block_layout(dt);
    n / blk * bytes
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn adreno_gemv_bw() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    println!("device: {}", be.capabilities().name);

    // Ceiling: one linear stream over 256 MiB.
    let bytes = 256usize << 20;
    let src = be.alloc(bytes, BufferUsage::Weights).unwrap();
    be.upload(src.as_ref(), &vec![0xA5u8; bytes]).unwrap();
    for groups in [288usize, 1152, 4608] {
        let dst = be.alloc(groups * 256 * 16, BufferUsage::Activations).unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(src.as_ref(), dst.as_ref(), bytes / 16, groups);
            let t = Instant::now();
            rec.finish().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("bw_scan {groups:5} wgs: {:6.1} GB/s", bytes as f64 / best / 1e9);
    }
    drop(src);

    let shapes: [(&str, usize, usize, DType); 7] = [
        ("q        ", 2816, 4096, DType::Q4_0),
        ("k/v      ", 2816, 2048, DType::Q4_0),
        ("o        ", 4096, 2816, DType::Q4_0),
        ("sh gate_up", 2816, 4224, DType::Q4_0),
        ("sh down  ", 2112, 2816, DType::Q4_0),
        ("expert gu", 2816, 1408, DType::Q4_0),
        ("head q8  ", 2816, 32768, DType::Q8_0),
    ];
    let x = be.alloc(4096 * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&vec![0.01f32; 4096])).unwrap();
    let y = be.alloc(32768 * 4, BufferUsage::Activations).unwrap();
    for (name, in_f, out_f, dt) in shapes {
        let wb = weight_bytes(dt, in_f * out_f);
        // Enough distinct copies to pass ~64 MB, so a rep never reads a cached weight.
        let copies = (64_000_000 / wb).clamp(2, 32);
        let ws: Vec<Box<dyn Buffer>> = (0..copies)
            .map(|_| {
                let b = be.alloc(wb, BufferUsage::Weights).unwrap();
                be.upload(b.as_ref(), &vec![0x11u8; wb]).unwrap();
                b
            })
            .collect();
        // The int8 decode path: the activation quantized once (`quant_q8`), then the int8 GEMV.
        let nblk = in_f / 32;
        let q8 = [in_f, nblk * 2, nblk * 2]
            .map(|bytes| be.alloc(bytes, BufferUsage::Activations).unwrap());
        let [qa, dact, sact] = q8.each_ref().map(|q| q.as_ref());
        for int8 in [false, true] {
            let record = |rec: &infr_vulkan::Recorder<'_>, w: &dyn Buffer| {
                if int8 {
                    rec.quant_q8(x.as_ref(), qa, dact, sact, 1, in_f);
                    rec.linear_mmv_mrow(dt, w, 0, qa, dact, sact, None, y.as_ref(), 1, in_f, out_f);
                } else {
                    rec.linear_native(dt, w, 0, x.as_ref(), y.as_ref(), 1, in_f, out_f);
                }
            };
            // Warm-up builds the pipelines.
            let rec = be.recorder().unwrap();
            record(&rec, ws[0].as_ref());
            rec.finish().unwrap();
            let reps = copies * 2;
            let mut best = f64::MAX;
            for _ in 0..3 {
                let rec = be.recorder().unwrap();
                for i in 0..reps {
                    record(&rec, ws[i % copies].as_ref());
                }
                let t = Instant::now();
                rec.finish().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!(
                "{name} {in_f:5}x{out_f:6} {dt:?} {}: {:7.1} us/dispatch {:6.1} GB/s ({} MB, {reps} reps)",
                if int8 { "int8" } else { "f32 " },
                best / reps as f64 * 1e6,
                (wb * reps) as f64 / best / 1e9,
                wb / 1_000_000
            );
        }
    }
}
