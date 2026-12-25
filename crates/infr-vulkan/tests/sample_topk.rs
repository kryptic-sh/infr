//! GPU stochastic sampler (`Recorder::sample_topk` / `Op::Sample`) vs the host reference: the same
//! logits and the same uniform draw pick the same token here, for draws away from a CDF boundary
//! (the shader's `exp` is not `math::exp`, so a seed need not reproduce the host's tokens in
//! general). The reference below is `infr_core::sampling`, the bounded top-k core the host sampler
//! and the CPU backend call, with the draw factored out.
//! Run: cargo test -p infr-vulkan --test sample_topk -- --ignored --nocapture
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn host_sample(logits: &[f32], k: usize, temp: f32, top_p: f32, u: f32) -> u32 {
    let (idx, probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
    idx[infr_core::sampling::draw(&probs, u).0] as u32
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_matches_host() {
    let be = VulkanBackend::new().unwrap();
    let n = 151_936usize; // qwen3 vocab
    // Deterministic pseudo-random logits (distinct values — exact ties would legitimately
    // diverge in sort order between the two implementations).
    let mut rng = rngr::XorShift64::new(0x2545F4914F6CDD1D);
    let logits: Vec<f32> = (0..n).map(|_| rng.next_f32() * 20.0 - 10.0).collect();
    let lb = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(lb.as_ref(), bytemuck::cast_slice(&logits))
        .unwrap();
    let (top_k, temp, top_p) = (20usize, 0.6f32, 0.95f32);
    let cand = be
        .alloc(2 * 256 * top_k * 4, BufferUsage::Activations)
        .unwrap();
    let ub = be.alloc(4, BufferUsage::Staging).unwrap();
    let ob = be.alloc(4, BufferUsage::Readback).unwrap();
    for i in 0..32 {
        let u = (i as f32 + 0.5) / 32.0;
        be.upload(ub.as_ref(), &u.to_le_bytes()).unwrap();
        let rec = be.recorder().unwrap();
        rec.sample_topk(
            lb.as_ref(),
            cand.as_ref(),
            ub.as_ref(),
            ob.as_ref(),
            n,
            top_k,
            temp,
            top_p,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        let gpu = u32::from_le_bytes(idb);
        let host = host_sample(&logits, top_k, temp, top_p, u);
        assert_eq!(gpu, host, "u={u}: gpu {gpu} != host {host}");
    }
}

/// One GPU draw over `logits` with uniform `u`.
fn gpu_sample(
    be: &VulkanBackend,
    logits: &[f32],
    top_k: usize,
    temp: f32,
    top_p: f32,
    u: f32,
) -> u32 {
    let n = logits.len();
    let lb = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(lb.as_ref(), bytemuck::cast_slice(logits))
        .unwrap();
    let cand = be
        .alloc(2 * 256 * top_k * 4, BufferUsage::Activations)
        .unwrap();
    let ub = be.alloc(4, BufferUsage::Staging).unwrap();
    let ob = be.alloc(4, BufferUsage::Readback).unwrap();
    be.upload(ub.as_ref(), &u.to_le_bytes()).unwrap();
    let rec = be.recorder().unwrap();
    rec.sample_topk(
        lb.as_ref(),
        cand.as_ref(),
        ub.as_ref(),
        ob.as_ref(),
        n,
        top_k,
        temp,
        top_p,
    );
    rec.finish().unwrap();
    let mut idb = [0u8; 4];
    be.download(ob.as_ref(), &mut idb).unwrap();
    u32::from_le_bytes(idb)
}

/// Exact ties at the k-th value must not evict a strictly greater one. Stage 1 gives each of its
/// 256 workgroups a contiguous slice; here the first slice holds 63 equal values and, at its
/// end, the one clear maximum, so far more than `top_k` values reach the k-th key. The maximum
/// carries essentially all the probability at this temperature, so every draw must return it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_keeps_the_maximum_past_exact_ties() {
    let be = VulkanBackend::new().unwrap();
    let slice = 64usize;
    let mut logits = vec![-10.0f32; 256 * slice];
    logits[..slice - 1].fill(1.0);
    let top = slice - 1;
    logits[top] = 5.0;
    for i in 0..8 {
        let u = (i as f32 + 0.5) / 8.0;
        let got = gpu_sample(&be, &logits, 4, 0.05, 1.0, u);
        assert_eq!(got, top as u32, "u={u}: the maximum was evicted by ties");
    }
}

/// Among exact ties the LOWEST indices are kept and ranked first, so the draw is a function of
/// the logits and `u` alone. All logits equal: the top 4 are tokens 0..4 in that order, each with
/// a quarter of the mass.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_breaks_exact_ties_by_lowest_index() {
    let be = VulkanBackend::new().unwrap();
    let logits = vec![0.0f32; 151_936];
    for (j, u) in [0.1f32, 0.35, 0.6, 0.85].into_iter().enumerate() {
        assert_eq!(gpu_sample(&be, &logits, 4, 1.0, 1.0, u), j as u32, "u={u}");
    }
}

/// `top_p` cuts on raw probabilities before `temperature`: on `[2.0, 0.0, 0.0]` with `temp = 0.6`
/// and `top_p = 0.9`, all three tokens stay in support (token 0 is ~0.9334 after temperature), so
/// draws above `0.9334` pick tokens 1 and 2 rather than collapsing onto token 0.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_cuts_top_p_before_temperature() {
    let be = VulkanBackend::new().unwrap();
    let logits = [2.0f32, 0.0, 0.0];
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.5), 0);
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.95), 1);
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.98), 2);
}
