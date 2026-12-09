//! Timing for the final-logit tail kernels (softcap, two-stage argmax). Their accuracy is the
//! per-kernel harness's (`kernel_precision`'s `softcap` and `argmax` families, plan 23 S5g).
//! Run: cargo test -p infr-vulkan --release --test logits_tail -- --ignored --nocapture
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_vulkan::VulkanBackend;

fn logits(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32 as f32 / u32::MAX as f32 - 0.5) * 60.0
        })
        .collect()
}

fn upload(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
    let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
    b
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn logits_tail_time() {
    let be = VulkanBackend::new().unwrap();
    let n: usize = std::env::var("INFR_LOGITS_TAIL_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(262144);
    let v = logits(n, 5);
    let x = upload(&be, &v);
    let y = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let part = be.alloc(512 * 4, BufferUsage::Activations).unwrap();
    let out = be.alloc(4, BufferUsage::Activations).unwrap();
    const REPS: usize = 64;
    // Microseconds per op in the host window, best of three, after one untimed run (pipeline
    // creation and first touch stay out of the runner's probe).
    let time = |f: &dyn Fn(&infr_vulkan::Recorder<'_>)| -> f64 {
        let run = || {
            infr_vulkan::bench::run(&be, REPS, |rec, _| {
                f(rec);
                Ok(())
            })
            .unwrap()
        };
        run();
        infr_testkit::bench::best_of(3, || run().host_per_op()).as_secs_f64() * 1e6
    };
    let sc = time(&|r| r.softcap(x.as_ref(), y.as_ref(), 30.0, n));
    let am = time(&|r| r.argmax(y.as_ref(), part.as_ref(), out.as_ref(), n, 1));
    println!("softcap {sc:.1} us   argmax {am:.1} us   (n {n}, {REPS} chained reps)");
}
