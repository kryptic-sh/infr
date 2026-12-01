//! Read bandwidth of the same 256 MiB weight buffer under different load patterns (`bw_probe.comp`),
//! against the bound-buffer streaming ceiling (`bw_scan`).
//!
//!   cargo test -p infr-vulkan --release --test adreno_read_probe -- --ignored --nocapture
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;
use std::time::Instant;

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn adreno_read_probe() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    println!("device: {}", be.capabilities().name);
    let bytes = 256usize << 20;
    let src = be.alloc(bytes, BufferUsage::Weights).unwrap();
    be.upload(src.as_ref(), &vec![0xA5u8; bytes]).unwrap();
    let addr = src.device_addr().expect("BDA weight");
    let labels = ["", "addr uvec4", "addr uint", "addr 18B blocks", "addr 4x uvec4"];
    for groups in [288usize, 1152, 4608] {
        let dst = be.alloc(groups * 256 * 16, BufferUsage::Activations).unwrap();
        let best_of = |record: &dyn Fn(&infr_vulkan::Recorder<'_>)| {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let rec = be.recorder().unwrap();
                record(&rec);
                let t = Instant::now();
                rec.finish().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            bytes as f64 / best / 1e9
        };
        let scan = best_of(&|rec| rec.bw_scan_at(src.as_ref(), dst.as_ref(), bytes / 16, groups));
        println!("{groups:5} wgs  bound vec4 (bw_scan): {scan:6.1} GB/s");
        for mode in 1..=4u32 {
            let gbs = best_of(&|rec| rec.bw_probe_at(mode, addr, bytes, dst.as_ref(), groups));
            println!("{groups:5} wgs  {:18}: {gbs:6.1} GB/s", labels[mode as usize]);
        }
    }
    // The same streaming read from host-visible, persistently mapped memory (where a disk read
    // could land without a copy).
    let host = be.alloc(bytes, BufferUsage::Staging).unwrap();
    be.upload(host.as_ref(), &vec![0xA5u8; bytes]).unwrap();
    for groups in [288usize, 1152] {
        let dst = be.alloc(groups * 256 * 16, BufferUsage::Activations).unwrap();
        let mut best = f64::MAX;
        for _ in 0..4 {
            let rec = be.recorder().unwrap();
            rec.bw_scan_at(host.as_ref(), dst.as_ref(), bytes / 16, groups);
            let t = Instant::now();
            rec.finish().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{groups:5} wgs  host-visible vec4 (bw_scan): {:6.1} GB/s", bytes as f64 / best / 1e9);
    }
    drop(host);
    // Short dispatches, as a decode step issues them: 192 MiB read in pieces of `piece` bytes,
    // each piece one dispatch, either all into the same output (a hazard between consecutive
    // dispatches) or each into its own output.
    let total = 192usize << 20;
    let groups = 1152;
    let outs: Vec<_> = (0..96)
        .map(|_| be.alloc(groups * 256 * 16, BufferUsage::Activations).unwrap())
        .collect();
    for piece in [2usize << 20, 6 << 20, 24 << 20, 96 << 20] {
        let n = total / piece;
        for own_out in [false, true] {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let rec = be.recorder().unwrap();
                for i in 0..n {
                    let out = if own_out { outs[i % outs.len()].as_ref() } else { outs[0].as_ref() };
                    rec.bw_probe_at(4, addr + (i * piece) as u64, piece, out, groups);
                }
                let t = Instant::now();
                rec.finish().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!(
                "piece {:3} MiB x{n:3} {}: {:6.1} us/dispatch {:6.1} GB/s",
                piece >> 20,
                if own_out { "own out " } else { "same out" },
                best / n as f64 * 1e6,
                total as f64 / best / 1e9
            );
        }
    }
}
