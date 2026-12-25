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
    let cand_bytes = if top_k == 0 {
        (2 * 256 * infr_vulkan::Recorder::SAMPLE_KMAX + 512) * 4
    } else {
        2 * 256 * top_k * 4
    };
    let cand = be.alloc(cand_bytes, BufferUsage::Activations).unwrap();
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

/// Full-vocabulary `top_k = 0` with `top_p < 1.0` on a peaked vocab-scale row matches the host
/// full-vocabulary reference across 32 uniform draws.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_zero_matches_host() {
    let be = VulkanBackend::new().unwrap();
    let n = 151_936usize;
    let mut rng = rngr::XorShift64::new(0x9E37_79B9_7F4A_7C15);
    // Peaked distribution: most logits in [-10, -2], top 12 tokens in [6, 12] so the nucleus
    // comfortably fits inside SAMPLE_KMAX while the full-vocab denominator includes all n logits.
    let mut logits: Vec<f32> = (0..n).map(|_| rng.next_f32() * 8.0 - 10.0).collect();
    for j in 0..12usize {
        let idx = (j * 11_117 + 53) % n;
        logits[idx] = 12.0 - j as f32 * 0.45;
    }
    let lb = be.alloc(n * 4, BufferUsage::Activations).unwrap();
    be.upload(lb.as_ref(), bytemuck::cast_slice(&logits))
        .unwrap();
    let (temp, top_p) = (0.6f32, 0.9f32);
    let cand = be
        .alloc(
            (2 * 256 * infr_vulkan::Recorder::SAMPLE_KMAX + 512) * 4,
            BufferUsage::Activations,
        )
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
            0,
            temp,
            top_p,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        let gpu = u32::from_le_bytes(idb);
        let host = host_sample(&logits, n, temp, top_p, u);
        assert_eq!(gpu, host, "u={u}: gpu {gpu} != host {host}");
    }
}

/// Full-vocabulary `top_k = 0` writes the `u32::MAX` overflow sentinel when the top-`SAMPLE_KMAX`
/// candidates do not reach `top_p` (and when `top_p >= 1.0` leaves significant tail mass outside
/// `SAMPLE_KMAX`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_zero_triggers_overflow_sentinel_on_flat_row() {
    let be = VulkanBackend::new().unwrap();
    let logits = vec![0.0f32; 1024];
    assert_eq!(gpu_sample(&be, &logits, 0, 1.0, 0.9, 0.5), u32::MAX);
    assert_eq!(gpu_sample(&be, &logits, 0, 1.0, 1.0, 0.5), u32::MAX);
}

/// Full-vocabulary `top_k = 0` uses the true full-vocabulary denominator (not just the top-64
/// candidates), handles `-INFINITY` logits without producing NaN, and handles small `n <= KMAX`
/// without overflowing.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_zero_full_vocab_denominator_and_small_n() {
    let be = VulkanBackend::new().unwrap();
    // 2 tokens at 2.0, 1022 tokens at 0.0:
    // - top-64-only denominator is 2*e^2 + 62 ~= 76.8 (top-64 mass = 1.0 >= 0.5),
    // - true full-vocab denominator is 2*e^2 + 1022 ~= 1036.8 (top-64 mass ~= 0.074 < 0.5).
    // Only a true full-vocab denominator detects the overflow and returns u32::MAX.
    let mut tail_heavy = vec![0.0f32; 1024];
    tail_heavy[10] = 2.0;
    tail_heavy[500] = 2.0;
    assert_eq!(
        gpu_sample(&be, &tail_heavy, 0, 1.0, 0.5, 0.5),
        u32::MAX,
        "full-vocab denominator must trigger overflow when tail mass dominates"
    );

    // Masked `-INFINITY` logits in the tail (including entire `-inf` slices) must not produce NaN.
    let mut masked = vec![f32::NEG_INFINITY; 1024];
    masked[7] = 3.0;
    masked[513] = 2.0;
    masked[1020] = 1.0;
    for i in 0..8 {
        let u = (i as f32 + 0.5) / 8.0;
        let gpu = gpu_sample(&be, &masked, 0, 0.8, 0.95, u);
        let host = host_sample(&masked, masked.len(), 0.8, 0.95, u);
        assert_eq!(gpu, host, "masked -inf u={u}: gpu {gpu} != host {host}");
    }

    // Small n <= SAMPLE_KMAX: top_p < 1.0 and top_p == 1.0 match host and never overflow.
    let small = [2.0f32, 0.0, 0.0];
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.5), 0);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.95), 1);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.98), 2);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 1.0, 0.98), 2);

    let flat_small = vec![0.0f32; 16];
    for top_p in [0.9f32, 1.0f32] {
        for i in 0..8 {
            let u = (i as f32 + 0.5) / 8.0;
            let gpu = gpu_sample(&be, &flat_small, 0, 1.0, top_p, u);
            let host = host_sample(&flat_small, flat_small.len(), 1.0, top_p, u);
            assert_eq!(
                gpu, host,
                "flat small n=16 top_p={top_p} u={u}: gpu {gpu} != host {host}"
            );
        }
    }
}

/// Chained `Recorder::sample_topk_chain` with `top_k = 0` reads its uniform from
/// `u_buf[params[0] & 63]`, matches the host on a peaked row, and returns `u32::MAX` on a flat
/// overflow row.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_chain_zero() {
    let be = VulkanBackend::new().unwrap();
    let n = 1024usize;
    let mut peaked = vec![-10.0f32; n];
    peaked[17] = 5.0;
    peaked[311] = 4.5;
    peaked[800] = 4.0;
    let flat = vec![0.0f32; n];

    let cand = be
        .alloc(
            (2 * 256 * infr_vulkan::Recorder::SAMPLE_KMAX + 512) * 4,
            BufferUsage::Activations,
        )
        .unwrap();
    let ub = be.alloc(64 * 4, BufferUsage::Staging).unwrap();
    let pb = be.alloc(8, BufferUsage::Staging).unwrap();
    let ob = be.alloc(4, BufferUsage::Readback).unwrap();

    let mut u_ring = [0.0f32; 64];
    for (slot, val) in u_ring.iter_mut().enumerate() {
        *val = (slot as f32 + 0.5) / 64.0;
    }
    be.upload(ub.as_ref(), bytemuck::cast_slice(&u_ring))
        .unwrap();

    let run = |logits: &[f32], pos: u32| -> u32 {
        let lb = be.alloc(n * 4, BufferUsage::Activations).unwrap();
        be.upload(lb.as_ref(), bytemuck::cast_slice(logits))
            .unwrap();
        let params = [pos, pos + 1];
        be.upload(pb.as_ref(), bytemuck::cast_slice(&params))
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.sample_topk_chain(
            lb.as_ref(),
            cand.as_ref(),
            ub.as_ref(),
            pb.as_ref(),
            ob.as_ref(),
            n,
            0,
            0.8,
            0.9,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        u32::from_le_bytes(idb)
    };

    for pos in [0u32, 7, 31, 63, 75] {
        let u = u_ring[(pos & 63) as usize];
        let gpu = run(&peaked, pos);
        let host = host_sample(&peaked, n, 0.8, 0.9, u);
        assert_eq!(gpu, host, "chain pos={pos} u={u}: gpu {gpu} != host {host}");
    }
    assert_eq!(run(&flat, 5), u32::MAX);
}
