#![cfg(not(target_os = "macos"))]
//! GPU stochastic sampler (`Recorder::sample_topk` / `Op::Sample`) vs the host reference: the same
//! logits and the same uniform draw pick the same token here, for draws away from a CDF boundary
//! (the shader's `exp` is not `math::exp`, so a seed need not reproduce the host's tokens in
//! general). The reference below is `infr_core::sampling`, the bounded top-k core the host sampler
//! and the CPU backend call, with the draw factored out.
//! Run: cargo test -p infr-vulkan --test sample_topk -- --ignored --nocapture
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

fn host_sample(logits: &[f32], k: usize, temp: f32, top_p: f32, min_p: f32, u: f32) -> u32 {
    let (mut idx, mut probs) = infr_core::sampling::top_k_support(logits, k, temp, top_p);
    if min_p > 0.0 && !idx.is_empty() {
        let maxl = logits[idx[0]];
        let min_logit = (maxl + infr_core::math::ln(min_p)).min(maxl);
        let kept = idx.iter().take_while(|&&i| logits[i] >= min_logit).count();
        idx.truncate(kept.max(1));
        probs.truncate(kept.max(1));
    }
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
            0.0,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        let gpu = u32::from_le_bytes(idb);
        let host = host_sample(&logits, top_k, temp, top_p, 0.0, u);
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
    min_p: f32,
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
        min_p,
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
        let got = gpu_sample(&be, &logits, 4, 0.05, 1.0, 0.0, u);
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
        assert_eq!(
            gpu_sample(&be, &logits, 4, 1.0, 1.0, 0.0, u),
            j as u32,
            "u={u}"
        );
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
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.0, 0.5), 0);
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.0, 0.95), 1);
    assert_eq!(gpu_sample(&be, &logits, 3, 0.6, 0.9, 0.0, 0.98), 2);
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
            0.0,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        let gpu = u32::from_le_bytes(idb);
        let host = host_sample(&logits, n, temp, top_p, 0.0, u);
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
    assert_eq!(gpu_sample(&be, &logits, 0, 1.0, 0.9, 0.0, 0.5), u32::MAX);
    assert_eq!(gpu_sample(&be, &logits, 0, 1.0, 1.0, 0.0, 0.5), u32::MAX);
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
        gpu_sample(&be, &tail_heavy, 0, 1.0, 0.5, 0.0, 0.5),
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
        let gpu = gpu_sample(&be, &masked, 0, 0.8, 0.95, 0.0, u);
        let host = host_sample(&masked, masked.len(), 0.8, 0.95, 0.0, u);
        assert_eq!(gpu, host, "masked -inf u={u}: gpu {gpu} != host {host}");
    }

    // Small n <= SAMPLE_KMAX: top_p < 1.0 and top_p == 1.0 match host and never overflow.
    let small = [2.0f32, 0.0, 0.0];
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.0, 0.5), 0);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.0, 0.95), 1);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 0.9, 0.0, 0.98), 2);
    assert_eq!(gpu_sample(&be, &small, 0, 0.6, 1.0, 0.0, 0.98), 2);

    let flat_small = vec![0.0f32; 16];
    for top_p in [0.9f32, 1.0f32] {
        for i in 0..8 {
            let u = (i as f32 + 0.5) / 8.0;
            let gpu = gpu_sample(&be, &flat_small, 0, 1.0, top_p, 0.0, u);
            let host = host_sample(&flat_small, flat_small.len(), 1.0, top_p, 0.0, u);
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
            0.0,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        u32::from_le_bytes(idb)
    };

    for pos in [0u32, 7, 31, 63, 75] {
        let u = u_ring[(pos & 63) as usize];
        let gpu = run(&peaked, pos);
        let host = host_sample(&peaked, n, 0.8, 0.9, 0.0, u);
        assert_eq!(gpu, host, "chain pos={pos} u={u}: gpu {gpu} != host {host}");
    }
    assert_eq!(run(&flat, 5), u32::MAX);
}

/// `min_p` matches the host reference across bounded `top_k`, full-vocabulary `top_k = 0`,
/// `top_p` + `min_p` intersection, and `min_p >= 1.0` (always keeping index 0).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_min_p_matches_host() {
    let be = VulkanBackend::new().unwrap();
    let n = 151_936usize;
    let mut rng = rngr::XorShift64::new(0xD1B5_4A32_D192_ED03);
    let mut logits: Vec<f32> = (0..n).map(|_| rng.next_f32() * 8.0 - 10.0).collect();
    for j in 0..16usize {
        let idx = (j * 9_137 + 19) % n;
        logits[idx] = 10.0 - j as f32 * 0.35;
    }

    // Bounded top_k with min_p + top_p, and full-vocab top_k = 0 with min_p alone and combined.
    for &(top_k, temp, top_p, min_p) in &[
        (20usize, 0.8f32, 1.0f32, 0.15f32),
        (20, 0.8, 0.95, 0.15),
        (0, 0.8, 1.0, 0.15),
        (0, 0.8, 0.95, 0.15),
        (20, 1.2, 1.0, 1.0),
        (0, 1.2, 1.0, 1.5),
    ] {
        let k_host = if top_k == 0 { n } else { top_k };
        for i in 0..16 {
            let u = (i as f32 + 0.5) / 16.0;
            let gpu = gpu_sample(&be, &logits, top_k, temp, top_p, min_p, u);
            let host = host_sample(&logits, k_host, temp, top_p, min_p, u);
            assert_eq!(
                gpu, host,
                "top_k={top_k} temp={temp} top_p={top_p} min_p={min_p} u={u}: gpu {gpu} != host {host}"
            );
        }
    }
}

/// Full-vocabulary `top_k = 0` with `min_p > 0`:
/// - When `min_p` cuts inside `SAMPLE_KMAX`, no overflow occurs even with `top_p = 1.0` and
///   `temp > 1.0` (or `top_p < 1.0` whose nucleus would not fit inside `SAMPLE_KMAX`).
/// - When the row is flat so `min_p` does not cut inside `SAMPLE_KMAX`, `u32::MAX` is returned.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_zero_min_p_avoids_overflow_and_overflows_when_flat() {
    let be = VulkanBackend::new().unwrap();
    let n = 1024usize;

    // 4 peaked tokens well above the 0.0 tail: `min_p = 0.2` gives `min_logit = 6.0 + ln(0.2) ≈ 4.39`,
    // cutting to those 4 tokens inside `SAMPLE_KMAX` even at `temp = 2.0` and `top_p = 1.0`.
    let mut peaked = vec![0.0f32; n];
    peaked[5] = 6.0;
    peaked[100] = 5.5;
    peaked[400] = 5.0;
    peaked[900] = 4.5;
    for &(temp, top_p) in &[(2.0f32, 1.0f32), (1.5, 0.99)] {
        for i in 0..8 {
            let u = (i as f32 + 0.5) / 8.0;
            let gpu = gpu_sample(&be, &peaked, 0, temp, top_p, 0.2, u);
            let host = host_sample(&peaked, n, temp, top_p, 0.2, u);
            assert_ne!(gpu, u32::MAX, "min_p cut must avoid overflow");
            assert_eq!(gpu, host, "temp={temp} top_p={top_p} u={u}");
        }
    }

    // Flat row: all 1024 tokens pass `min_p = 0.1`, so `min_p` does not cut inside `SAMPLE_KMAX`
    // and the shader must return the `u32::MAX` overflow sentinel.
    let flat = vec![0.0f32; n];
    assert_eq!(gpu_sample(&be, &flat, 0, 1.0, 1.0, 0.1, 0.5), u32::MAX);
    assert_eq!(gpu_sample(&be, &flat, 0, 1.5, 1.0, 0.1, 0.5), u32::MAX);
    assert_eq!(gpu_sample(&be, &flat, 0, 1.0, 0.9, 0.1, 0.5), u32::MAX);
}

/// Chained `Recorder::sample_topk_chain` with `top_k = 0, top_p = 1.0, min_p > 0` reads its
/// uniform from `u_buf[params[0] & 63]`, matches the host on a peaked row, and returns
/// `u32::MAX` on a flat overflow row.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn sample_topk_chain_min_p() {
    let be = VulkanBackend::new().unwrap();
    let n = 1024usize;
    let mut peaked = vec![-10.0f32; n];
    peaked[17] = 5.0;
    peaked[311] = 4.6;
    peaked[800] = 4.2;
    peaked[901] = 1.0; // cut by min_p = 0.2 (min_logit ≈ 3.39)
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
            1.2,
            1.0,
            0.2,
        );
        rec.finish().unwrap();
        let mut idb = [0u8; 4];
        be.download(ob.as_ref(), &mut idb).unwrap();
        u32::from_le_bytes(idb)
    };

    for pos in [0u32, 7, 31, 63, 75] {
        let u = u_ring[(pos & 63) as usize];
        let gpu = run(&peaked, pos);
        let host = host_sample(&peaked, n, 1.2, 1.0, 0.2, u);
        assert_eq!(
            gpu, host,
            "chain min_p pos={pos} u={u}: gpu {gpu} != host {host}"
        );
    }
    assert_eq!(run(&flat, 5), u32::MAX);
}

/// Host reference matching `Penalties::apply` for `penalties_matches_host_repeat_presence_frequency`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors Op::Penalties fields directly"
)]
fn host_apply_penalties(
    logits: &mut [f32],
    hist: &[u32],
    prompt_len: u32,
    seed_len: u32,
    last_n: u32,
    repeat: f32,
    presence: f32,
    frequency: f32,
    pos: u32,
) {
    if prompt_len == 0 || pos + 1 < prompt_len {
        return;
    }
    let cursor = (seed_len + (pos - (prompt_len - 1))) as usize;
    let do_repeat = repeat != 1.0 && last_n > 0;
    let do_pf = presence != 0.0 || frequency != 0.0;
    if do_repeat {
        let win_lo = cursor.saturating_sub(last_n as usize);
        let mut seen = std::collections::HashSet::new();
        for &t in &hist[win_lo..cursor] {
            if seen.insert(t)
                && let Some(l) = logits.get_mut(t as usize)
            {
                let scaled = if *l > 0.0 { *l / repeat } else { *l * repeat };
                *l = if l.is_finite() {
                    scaled.clamp(f32::MIN, f32::MAX)
                } else {
                    scaled
                };
            }
        }
    }
    if do_pf {
        let mut counts = std::collections::HashMap::<u32, u32>::new();
        for &t in &hist[seed_len as usize..cursor] {
            *counts.entry(t).or_insert(0) += 1;
        }
        for (t, c) in counts {
            if let Some(l) = logits.get_mut(t as usize) {
                let shifted = *l - (presence + frequency * c as f32);
                *l = if l.is_finite() {
                    shifted.clamp(f32::MIN, f32::MAX)
                } else {
                    shifted
                };
            }
        }
    }
}

/// On-device `Recorder::penalties`, `Recorder::penalties_dyn`, and `Recorder::hist_log` match the
/// host `Penalties::apply` semantics bit-for-bit across prompt-tail seeding, distinct-once
/// `repeat_penalty` + `last_n` eviction, `presence`/`frequency` ignoring prompt tail, `-inf`
/// preservation, finite clamping, out-of-range/`u32::MAX` skipping, sparse-clearing `state`, and
/// the `pos + 1 < prompt_len` guard.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn penalties_matches_host_repeat_presence_frequency() {
    let be = VulkanBackend::new().unwrap();
    let vocab = 64usize;
    let mut base_logits = vec![0.0f32; vocab];
    for (i, v) in base_logits.iter_mut().enumerate() {
        *v = (i as f32 - 30.0) * 0.25;
    }
    base_logits[0] = 0.0; // zero boundary (l > 0.0 is false)
    base_logits[3] = f32::NEG_INFINITY; // masked -inf must stay -inf
    base_logits[4] = f32::MAX * 0.9; // finite clamp under extreme repeat < 1.0
    base_logits[5] = -f32::MAX * 0.9; // finite clamp under extreme repeat > 1.0

    let lb = be.alloc(vocab * 4, BufferUsage::Activations).unwrap();
    let sb = be.alloc(vocab * 4, BufferUsage::Activations).unwrap();
    let hb = be.alloc(32 * 4, BufferUsage::Staging).unwrap();
    let pb = be.alloc(8, BufferUsage::Staging).unwrap();
    let idb = be.alloc(4, BufferUsage::Staging).unwrap();

    // Prompt tail (seed_len = 4): [1, 2, 1, 3] (token 1 repeated twice in prompt, token 3 is -inf)
    // Generated tokens (starting at index 4): [2, 5, 2, 0, u32::MAX, 100, 6]
    let hist: Vec<u32> = vec![1, 2, 1, 3, 2, 5, 2, 0, u32::MAX, 100, 6];
    be.upload(hb.as_ref(), bytemuck::cast_slice(&hist)).unwrap();

    // 1. Pre-frontier guard (`pos + 1 < prompt_len`): logits untouched.
    be.upload(lb.as_ref(), bytemuck::cast_slice(&base_logits))
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.penalties(
        hb.as_ref(),
        lb.as_ref(),
        sb.as_ref(),
        vocab as u32,
        5, // prompt_len
        4, // seed_len
        4, // last_n
        1.25,
        0.5,
        0.2,
        2, // pos = 2 -> pos + 1 = 3 < 5
    );
    rec.finish().unwrap();
    let mut got = vec![0.0f32; vocab];
    be.download(lb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..vocab {
        assert_eq!(
            got[i].to_bits(),
            base_logits[i].to_bits(),
            "pre-frontier idx {i}"
        );
    }

    // 2. Static `penalties` at frontier (`pos = 4`, cursor = 4: prompt tail only; presence/freq
    // must ignore prompt tail, repeat applies once to distinct {1, 2, 3} with -inf preserved).
    be.upload(lb.as_ref(), bytemuck::cast_slice(&base_logits))
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.penalties(
        hb.as_ref(),
        lb.as_ref(),
        sb.as_ref(),
        vocab as u32,
        5,
        4,
        4,
        1.5,
        0.7,
        0.3,
        4,
    );
    rec.finish().unwrap();
    be.download(lb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let mut want = base_logits.clone();
    host_apply_penalties(&mut want, &hist, 5, 4, 4, 1.5, 0.7, 0.3, 4);
    for i in 0..vocab {
        assert_eq!(got[i].to_bits(), want[i].to_bits(), "frontier idx {i}");
    }
    // Verify `state` was sparse-cleared back to zero.
    let mut state_words = vec![0u32; vocab];
    be.download(sb.as_ref(), bytemuck::cast_slice_mut(&mut state_words))
        .unwrap();
    assert!(
        state_words.iter().all(|&w| w == 0),
        "state must be sparse-cleared to 0"
    );

    // 3. Static `penalties` after 7 generated tokens (`pos = 11`, cursor = 11) with `last_n = 4`:
    // token 1 evicted from repeat window, token 2 evicted from repeat window (last at idx 6,
    // window is [7..11) = [0, u32::MAX, 100, 6]) while token 2 STILL gets presence + 2*frequency!
    // Token 5 also gets finite clamping under extreme repeat (test with last_n = 6 too).
    for &(last_n, repeat, presence, frequency) in &[
        (4u32, 1.5f32, 0.7f32, 0.3f32),
        (6, 2.0, 0.4, 0.25),
        (8, 0.5, 0.0, 0.0), // extreme repeat < 1.0 + finite clamp on idx 4 if in window
    ] {
        be.upload(lb.as_ref(), bytemuck::cast_slice(&base_logits))
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.penalties(
            hb.as_ref(),
            lb.as_ref(),
            sb.as_ref(),
            vocab as u32,
            5,
            4,
            last_n,
            repeat,
            presence,
            frequency,
            11,
        );
        rec.finish().unwrap();
        be.download(lb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let mut want = base_logits.clone();
        host_apply_penalties(
            &mut want, &hist, 5, 4, last_n, repeat, presence, frequency, 11,
        );
        for i in 0..vocab {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "last_n={last_n} repeat={repeat} idx {i}: gpu={} host={}",
                got[i],
                want[i]
            );
        }
        be.download(sb.as_ref(), bytemuck::cast_slice_mut(&mut state_words))
            .unwrap();
        assert!(state_words.iter().all(|&w| w == 0));
    }

    // 4. `hist_log` + `penalties_dyn`: seed `[10, 4]` (seed_len=2, prompt_len=3), log token 4 at
    // `pos = 2` via `hist_log` (writes `hist[2] = 4`), then run `penalties_dyn` at `pos = 3` with
    // `repeat = 0.5` (saturating `base_logits[4]` to `f32::MAX`) + `presence = 1.0, frequency = 0.5`.
    let dyn_hist_init: Vec<u32> = vec![10, 4, 0, 0];
    be.upload(hb.as_ref(), bytemuck::cast_slice(&dyn_hist_init))
        .unwrap();
    be.upload(pb.as_ref(), bytemuck::cast_slice(&[2u32, 3u32]))
        .unwrap();
    be.upload(idb.as_ref(), bytemuck::cast_slice(&[4u32]))
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.hist_log(pb.as_ref(), idb.as_ref(), hb.as_ref(), 3, 2);
    rec.finish().unwrap();

    be.upload(lb.as_ref(), bytemuck::cast_slice(&base_logits))
        .unwrap();
    be.upload(pb.as_ref(), bytemuck::cast_slice(&[3u32, 4u32]))
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.penalties_dyn(
        hb.as_ref(),
        pb.as_ref(),
        lb.as_ref(),
        sb.as_ref(),
        vocab as u32,
        3,
        2,
        4,
        0.5,
        1.0,
        0.5,
    );
    rec.finish().unwrap();
    be.download(lb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let mut want = base_logits.clone();
    host_apply_penalties(&mut want, &[10, 4, 4, 0], 3, 2, 4, 0.5, 1.0, 0.5, 3);
    for i in 0..vocab {
        assert_eq!(
            got[i].to_bits(),
            want[i].to_bits(),
            "penalties_dyn idx {i}: gpu={} host={}",
            got[i],
            want[i]
        );
    }
    assert!(
        got[4].is_finite(),
        "extreme repeat must saturate finite logit"
    );
    be.download(sb.as_ref(), bytemuck::cast_slice_mut(&mut state_words))
        .unwrap();
    assert!(state_words.iter().all(|&w| w == 0));
}
