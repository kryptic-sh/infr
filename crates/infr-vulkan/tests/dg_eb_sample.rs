#![cfg(not(target_os = "macos"))]
// DiffusionGemma (docs/models/diffusion-gemma.md): validates the fused GPU entropy-bound
// sampler reduction (`dg_eb_sample.comp`, `Op::EbSample`'s lowering) against a host reference
// that's a straight port of `infr_core::sampling::eb_sample_row` — same math, same
// iteration order — so a divergence here means the GPU kernel, not the host sampler, is wrong.
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::graph::{Graph, Op};
use infr_core::tensor::{DType, TensorDesc};
use infr_vulkan::VulkanBackend;

/// Host reference: `infr_core::sampling::eb_sample_row`'s steps with std's `exp`/`ln` (argmax over
/// `raw*temp_inv`, softmax entropy, forward-CDF multinomial draw against `u`), plus the row's
/// `max z` and `Z` the op also writes.
fn host_reduce(row: &[f32], temp_inv: f32, u: f32) -> (u32, f32, u32, f32, f32) {
    let vocab = row.len();
    let mut m = f32::NEG_INFINITY;
    let mut amax = 0u32;
    for (v, &raw) in row.iter().enumerate() {
        let z = raw * temp_inv;
        if z > m {
            m = z;
            amax = v as u32;
        }
    }
    let mut escratch = vec![0f32; vocab];
    let mut z_sum = 0f32;
    for (v, &raw) in row.iter().enumerate() {
        let e = (raw * temp_inv - m).exp();
        escratch[v] = e;
        z_sum += e;
    }
    let target = u * z_sum;
    let mut cum = 0f32;
    let mut h = 0f32;
    let mut sampled = (vocab - 1) as u32;
    let mut picked = false;
    for (v, &e) in escratch.iter().enumerate() {
        let p = e / z_sum;
        if p > 0.0 {
            h -= p * p.ln();
        }
        cum += e;
        if !picked && cum >= target {
            sampled = v as u32;
            picked = true;
        }
    }
    (amax, h, sampled, m, z_sum)
}

/// Deterministic LCG for reproducible test logits. Its increment is 1, not the PCG increment of
/// `rngr::Lcg64`, so it is a different generator and stays local to keep this test's sequence.
struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 // roughly [-1, 1)
    }
    fn next_u01(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 // [0, 1)
    }
}

/// Realistic-shape logits: mostly small noise plus a handful of "hot" spikes — like a real
/// model's vocab logits (a few plausible tokens dominate, the rest is noise floor), UNLIKE flat
/// random noise across the whole vocab. This matters at `vocab` ~ 262144: a near-uniform
/// distribution's CDF crossing point is maximally sensitive to floating-point summation-order
/// drift (the GPU's chunked reduction and the host's flat serial sum are algebraically the same
/// sum but not bit-identical — non-associative fp), which can shift the "exact index" the
/// multinomial draw lands on by a few slots even though both sides agree on the underlying
/// distribution to high precision. A peaked distribution (this sampler's actual operating regime:
/// `denoiser[pos]` is only ever CONSUMED for LOW-entropy — i.e. peaked — accepted positions, see
/// `denoise_block`) keeps the crossing point in a well-conditioned region, so the exact-match bar
/// holds without weakening it.
fn peaked_logits(rng: &mut Lcg, vocab: usize, n_hot: usize) -> Vec<f32> {
    let mut row: Vec<f32> = (0..vocab).map(|_| rng.next_f32() * 0.5).collect();
    for _ in 0..n_hot {
        let idx = (rng.next_u01() * vocab as f32) as usize % vocab;
        row[idx] += 20.0 + rng.next_f32() * 5.0;
    }
    row
}

fn run_case(be: &VulkanBackend, rows: usize, vocab: usize, temp_inv: f32, seed: u64) {
    let mut rng = Lcg(seed | 1);
    let logits: Vec<f32> = (0..rows * vocab).map(|_| rng.next_f32() * 8.0).collect();
    run_case_with(be, rows, vocab, temp_inv, &mut rng, logits);
}

fn run_case_peaked(be: &VulkanBackend, rows: usize, vocab: usize, temp_inv: f32, seed: u64) {
    let mut rng = Lcg(seed | 1);
    let mut logits = Vec::with_capacity(rows * vocab);
    for _ in 0..rows {
        logits.extend(peaked_logits(&mut rng, vocab, 5));
    }
    run_case_with(be, rows, vocab, temp_inv, &mut rng, logits);
}

fn run_case_with(
    be: &VulkanBackend,
    rows: usize,
    vocab: usize,
    temp_inv: f32,
    rng: &mut Lcg,
    logits: Vec<f32>,
) {
    let u: Vec<f32> = (0..rows).map(|_| rng.next_u01()).collect();
    run_rows(be, rows, vocab, temp_inv, logits, u);
}

fn run_rows(
    be: &VulkanBackend,
    rows: usize,
    vocab: usize,
    temp_inv: f32,
    logits: Vec<f32>,
    u: Vec<f32>,
) {
    run_rows_stats(be, rows, vocab, temp_inv, logits, u, true);
}

/// One `[rows, n]` case bound with or without the optional `dst_max`/`dst_z` outputs.
fn run_rows_stats(
    be: &VulkanBackend,
    rows: usize,
    vocab: usize,
    temp_inv: f32,
    logits: Vec<f32>,
    u: Vec<f32>,
    want_stats: bool,
) {
    assert_eq!(logits.len(), rows * vocab);
    assert_eq!(u.len(), rows);

    let want: Vec<(u32, f32, u32, f32, f32)> = (0..rows)
        .map(|r| host_reduce(&logits[r * vocab..(r + 1) * vocab], temp_inv, u[r]))
        .collect();

    let logits_buf = be
        .alloc(logits.len() * 4, BufferUsage::Activations)
        .unwrap();
    be.upload(logits_buf.as_ref(), bytemuck::cast_slice(&logits))
        .unwrap();
    // The op's `draws`: one uniform per row, then the temperature divisor.
    let mut draws = u.clone();
    draws.push(temp_inv);
    let draws_buf = be.alloc(draws.len() * 4, BufferUsage::Staging).unwrap();
    be.upload(draws_buf.as_ref(), bytemuck::cast_slice(&draws))
        .unwrap();
    let argmax_buf = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
    let entropy_buf = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
    let sampled_buf = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
    let max_buf = want_stats.then(|| be.alloc(rows * 4, BufferUsage::Readback).unwrap());
    let z_buf = want_stats.then(|| be.alloc(rows * 4, BufferUsage::Readback).unwrap());

    let f32d = |shape| TensorDesc::new(shape, DType::F32);
    let mut g = Graph::new();
    let x = g.input(f32d(vec![rows, vocab]));
    let d = g.input(f32d(vec![rows + 1]));
    let [argmax, entropy, sampled] = [(); 3].map(|()| g.output(f32d(vec![rows])));
    let dst_max = want_stats.then(|| g.output(f32d(vec![rows])));
    let dst_z = want_stats.then(|| g.output(f32d(vec![rows])));
    g.push(Op::EbSample {
        x,
        draws: d,
        dst_argmax: argmax,
        dst_entropy: entropy,
        dst_sampled: sampled,
        dst_max,
        dst_z,
        rows: rows as u32,
        n: vocab as u32,
    });
    let mut binds = Bindings::new();
    binds.bind(x, logits_buf.as_ref());
    binds.bind(d, draws_buf.as_ref());
    binds.bind(argmax, argmax_buf.as_ref());
    binds.bind(entropy, entropy_buf.as_ref());
    binds.bind(sampled, sampled_buf.as_ref());
    if let (Some(id), Some(buf)) = (dst_max, max_buf.as_ref()) {
        binds.bind(id, buf.as_ref());
    }
    if let (Some(id), Some(buf)) = (dst_z, z_buf.as_ref()) {
        binds.bind(id, buf.as_ref());
    }
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    // The sampler's graph is not a forward: the submit splitter must not learn from it.
    assert_eq!(
        be.last_forward_dispatches(),
        0,
        "the sample fed the submit splitter"
    );

    let mut argmax_out = vec![0u8; rows * 4];
    be.download(argmax_buf.as_ref(), &mut argmax_out).unwrap();
    let argmax_got: &[u32] = bytemuck::cast_slice(&argmax_out);
    let mut entropy_out = vec![0u8; rows * 4];
    be.download(entropy_buf.as_ref(), &mut entropy_out).unwrap();
    let entropy_got: &[f32] = bytemuck::cast_slice(&entropy_out);
    let mut sampled_out = vec![0u8; rows * 4];
    be.download(sampled_buf.as_ref(), &mut sampled_out).unwrap();
    let sampled_got: &[u32] = bytemuck::cast_slice(&sampled_out);

    for r in 0..rows {
        let (want_amax, want_h, want_sampled, _, _) = want[r];
        assert_eq!(
            argmax_got[r], want_amax,
            "row {r} (rows={rows} vocab={vocab}): argmax got {} want {want_amax}",
            argmax_got[r]
        );
        let rel = (entropy_got[r] - want_h).abs() / want_h.abs().max(1e-6);
        assert!(
            rel < 1e-3 || (entropy_got[r] - want_h).abs() < 1e-4,
            "row {r} (rows={rows} vocab={vocab}): entropy got {} want {want_h} (rel {rel})",
            entropy_got[r]
        );
        assert_eq!(
            sampled_got[r], want_sampled,
            "row {r} (rows={rows} vocab={vocab}): sampled got {} want {want_sampled}",
            sampled_got[r]
        );
    }

    if want_stats {
        let mut max_out = vec![0u8; rows * 4];
        be.download(max_buf.as_ref().unwrap().as_ref(), &mut max_out)
            .unwrap();
        let max_got: &[f32] = bytemuck::cast_slice(&max_out);
        let mut z_out = vec![0u8; rows * 4];
        be.download(z_buf.as_ref().unwrap().as_ref(), &mut z_out)
            .unwrap();
        let z_got: &[f32] = bytemuck::cast_slice(&z_out);
        for r in 0..rows {
            let (_, _, _, want_max, want_z) = want[r];
            assert_eq!(
                max_got[r], want_max,
                "row {r} (rows={rows} vocab={vocab}): max got {} want {want_max}",
                max_got[r]
            );
            let zrel = (z_got[r] - want_z).abs() / want_z.abs().max(1e-6);
            assert!(
                zrel < 1e-3 || (z_got[r] - want_z).abs() < 1e-4,
                "row {r} (rows={rows} vocab={vocab}): Z got {} want {want_z} (rel {zrel})",
                z_got[r]
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_eb_sample_matches_host_reference() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    // Small, non-power-of-two vocab (exercises the tail of both the strided and the 256-chunked
    // passes) at a few temperatures.
    run_case(&be, 5, 1000, 1.0, 1);
    run_case(&be, 3, 777, 0.5, 2);
    run_case(&be, 8, 2049, 2.0, 3);
    // Production-scale shape: diffusiongemma's real canvas/vocab (262144) — the case the kernel
    // exists for. Peaked logits (see `peaked_logits`'s doc) — this sampler's real operating
    // regime — keep the CDF crossing well-conditioned at this width. Fewer rows to keep it fast.
    run_case_peaked(&be, 4, 262144, 1.3, 4);
    eprintln!("Vulkan dg_eb_sample OK (matches host reference across all shapes)");
}

/// Near-tie rows and draws landing exactly on chunk boundaries: tied maxima inside one chunk
/// and across adjacent chunks keep the lowest index; draws at a chunk's last element (and across
/// the seam between chunks) pick the same element the host's serial CDF walk does. The chunk sums
/// are exact for these rows, so the exact-id assert isolates the chunk order and tie-break.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_eb_sample_holds_near_ties_and_chunk_boundaries() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let vocab = 2048usize;
    // The row is split into WG_X chunks (256 on a device that admits a 256-thread workgroup);
    // `chunk` is that 256-thread chunk size, so on a narrower workgroup the boundary draws below
    // are ordinary draws in whichever chunk contains them and the expected ids still hold.
    let chunk = vocab / 256;
    let mut logits = vec![-1000.0f32; 7 * vocab];
    // Row 0: equal maxima in two different chunks -> lowest index wins; u = 0.25 lands on 5.
    logits[5] = 5.0;
    logits[1500] = 5.0;
    // Row 1: a near tie across chunks (two ULPs below 5.0): argmax is 7, and u = 0.75 reaches 1500.
    logits[vocab + 7] = 5.0;
    logits[vocab + 1500] = 5.0 - f32::EPSILON * 8.0;
    // Row 2: tied maxima within one chunk (indices 10, 11) -> argmax 10, draw past the first hits 11.
    logits[2 * vocab + 10] = 5.0;
    logits[2 * vocab + 11] = 5.0;
    // Row 3: tied maxima straddling the chunk 0/1 seam (indices 7, 8) -> argmax 7; draw 0.75 -> 8.
    logits[3 * vocab + chunk - 1] = 5.0;
    logits[3 * vocab + chunk] = 5.0;
    // Rows 4-6: flat rows with draws exactly on chunk boundaries (landing on the last element of
    // the chunk before the boundary).
    for r in 4..7 {
        for v in 0..vocab {
            logits[r * vocab + v] = 0.25;
        }
    }
    let u = vec![
        0.25,                                // row 0 -> 5
        0.75,                                // row 1 -> 1500
        0.6,                                 // row 2 -> 11
        0.75,                                // row 3 -> 8
        (3 * chunk) as f32 / vocab as f32,   // row 4: target 24 -> index 23
        (100 * chunk) as f32 / vocab as f32, // row 5: target 800 -> index 799
        (7 * chunk) as f32 / vocab as f32,   // row 6: target 56 -> index 55 (chunk 6 last)
    ];
    run_rows(&be, 7, vocab, 1.0, logits, u);
}

/// The folded sampler with `dst_max`/`dst_z` left absent (the shape Metal's denoise graph builds)
/// binds its dummy stats buffers and still returns the host-reference ids and entropy exactly.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn dg_eb_sample_without_stats_matches_host_reference() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let (rows, vocab, temp_inv) = (4usize, 2049usize, 1.3f32);
    let mut rng = Lcg(23);
    let mut logits = Vec::new();
    for _ in 0..rows {
        logits.extend(peaked_logits(&mut rng, vocab, 5));
    }
    let u: Vec<f32> = (0..rows).map(|_| rng.next_u01()).collect();
    run_rows_stats(&be, rows, vocab, temp_inv, logits.clone(), u.clone(), false);
    run_rows_stats(&be, rows, vocab, temp_inv, logits, u, true);
}
