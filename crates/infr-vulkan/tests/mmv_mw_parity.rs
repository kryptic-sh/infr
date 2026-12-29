#![cfg(not(target_os = "macos"))]
//! The multi-warp dp4a decode GEMV (`native_mmv_mw.comp`, wave32-native route) must match the
//! validated 64-thread `native_mmv` dp4a kernel at the real projection shapes — both quantize the
//! activation identically (quant_q8) and use the identical `mmv_dpsub` math, differing ONLY in the
//! reduction (warp-per-row subgroupAdd vs shared-tree) and lane→sub-block mapping, so the gap is
//! pure float-reassociation. Proves mmv_mw inherits native_mmv's correctness. Run:
//!   cargo test -p infr-vulkan --test mmv_mw_parity -- --ignored --nocapture
use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

/// Bytes per block, from the shared decode spec (`infr_core::decode_spec` via
/// `infr_gguf::block_layout`) — not a hand-kept local table.
fn blk_bytes(dt: DType) -> usize {
    infr_gguf::block_layout(dt).1
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mw_matches_native_mmv() {
    // No wave32-native gate: the kernel pins requiredSubgroupSize = sg_pref (32 outside Intel)
    // and every device the backend accepts can pin 32 — so this validates on AMD/RADV too. No
    // decode tier dispatches this kernel (see the adapter's mmv_mw_choice); this test does.
    let be = VulkanBackend::new().unwrap();
    // (in_f, out_f, dtype) — the decode projection shapes mmv_mw serves.
    let shapes = [
        (2048usize, 2048usize, DType::Q4K), // q / o
        (2048, 6144, DType::Q4K),           // gate+up (fused)
        (6144, 2048, DType::Q4K),           // down
        (2048, 2048, DType::Q6K),
        (6144, 2048, DType::Q6K),   // down-q6
        (2048, 151936, DType::Q6K), // lm_head (odd out_f: 151936 % 8 != 0)
    ];
    let xmax = 6144;
    let xs: Vec<f32> = (0..xmax)
        .map(|i| ((i % 61) as f32 - 30.0) * 0.013)
        .collect();
    let x = be.alloc(xmax * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let read = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<f32> {
        let mut out = vec![0u8; n * 4];
        be.download(b, &mut out).unwrap();
        bytemuck::cast_slice::<u8, f32>(&out).to_vec()
    };

    let mut worst = 0f32;
    for (in_f, out_f, dt) in shapes {
        let wbytes = in_f * out_f / 256 * blk_bytes(dt);
        let mut src: Vec<u8> = (0..wbytes)
            .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        for blk in src.chunks_exact_mut(blk_bytes(dt)) {
            match dt {
                DType::Q4K => {
                    blk[0..2].copy_from_slice(&[0x00, 0x1C]); // d = 1.0 (f16)
                    blk[2..4].copy_from_slice(&[0x00, 0x18]); // dmin
                }
                DType::Q6K => blk[208..210].copy_from_slice(&[0x00, 0x1C]),
                _ => unreachable!(),
            }
        }
        let w = be.alloc(wbytes, BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let nblk = in_f / 32;
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let y_ref = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let y_mw = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.quant_q8(
            x.as_ref(),
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            1,
            in_f,
        );
        rec.linear_mmv(
            dt,
            w.as_ref(),
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            y_ref.as_ref(),
            in_f,
            out_f,
        );
        rec.finish().unwrap();
        let r = read(y_ref.as_ref(), out_f);
        for warps in [4u32, 8u32] {
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_mw(
                dt,
                warps,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y_mw.as_ref(),
                in_f,
                out_f,
            )
            .unwrap();
            rec.finish().unwrap();
            let g = read(y_mw.as_ref(), out_f);
            // Mixed abs/rel metric: the pure-relative form blew up on near-zero lm_head outputs
            // (ref 2.92e-4 vs mw 2.96e-4 — a 4e-6 reassociation residue reading as 1.3e-2 "rel")
            // once this test started actually running on RADV (it used to skip on subgroup_max
            // != 32). An absolute floor of 1e-4 covers the cancellation band; genuinely wrong
            // math (bad scale/nibble map) is orders of magnitude above both bounds.
            let mut mr = 0f32;
            let (mut wa, mut wb) = (0f32, 0f32);
            for (a, b) in r.iter().zip(&g) {
                let e = infr_testkit::nan_max((a - b).abs() - 1e-4, 0.0)
                    / (a.abs().max(b.abs()) + 1e-6);
                if e > mr || e.is_nan() {
                    mr = e;
                    wa = *a;
                    wb = *b;
                }
            }
            worst = worst.max(mr);
            println!(
                "  {dt:?} in{in_f} out{out_f} W{warps}: max rel err {mr:.2e} (worst ref {wa:.6} vs mw {wb:.6})"
            );
            assert!(
                mr < 5e-3,
                "{dt:?} {in_f}x{out_f} W{warps}: mmv_mw diverges from native_mmv (rel {mr:.2e})"
            );
        }
    }
    println!("mmv_mw == native_mmv within reassociation tolerance (worst {worst:.2e})");
}

// ── Q2_K / Q3_K host-reference parity + determinism (Intel R3 dtypes) ────────────────────────────
// Q2_K/Q3_K have NO native_mmv (64-thread tree) twin to diff against, so the reference is the
// kernel's integer math replayed on the host from the GPU's own quant_q8 outputs (qa/dact read
// back), summed in f64. Weight banks are APERIODIC random bytes (the Q6_K mmq lesson: a
// 64-periodic input hid a nibble-map transposition) with sane f16 block scales patched in.
//
// An output is scored by its error over the sum of the sizes of its terms, not over the output
// itself: where large terms cancel to nearly nothing, the rounding of the terms is unrelated to
// the size of what is left. A term is one product the kernel adds as floats: per 16-element scale
// group the scaled integer dot, and for Q2_K the scaled min times the activation sum beside it.
// The integer dot is exact, so cancellation inside it does not widen the scale.

/// Largest accepted `host_score`: measured, about twice the worst score a GPU has given. The host
/// test below shows what it still catches.
const Q23_HOST_BOUND: f64 = 1.5e-7;

/// (in_f, out_f, dtype): projection-band + lm_head-ish shapes (odd out_f exercises the tail).
const Q23_SHAPES: [(usize, usize, DType); 6] = [
    (2048, 2048, DType::Q2K),
    (6144, 2048, DType::Q2K),
    (2048, 6145, DType::Q2K), // odd out_f: padding-workgroup guard
    (2048, 2048, DType::Q3K),
    (6144, 2048, DType::Q3K),
    (2048, 6145, DType::Q3K),
];

fn f16b(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_le_bytes()
}

fn f16v(lo: u8, hi: u8) -> f32 {
    half::f16::from_le_bytes([lo, hi]).to_f32()
}

fn q23_activation(in_f: usize) -> Vec<f32> {
    (0..in_f)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.011 + ((i % 7) as f32) * 0.003)
        .collect()
}

/// Aperiodic random bank (multiplicative hash of the byte index), each block's f16 scales then
/// patched to sane, block-varying values. A bank with fewer rows is a prefix of a longer one.
fn q23_bank(in_f: usize, out_f: usize, dt: DType) -> Vec<u8> {
    let mut src: Vec<u8> = (0..in_f * out_f / 256 * blk_bytes(dt))
        .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
        .collect();
    for (bi, b) in src.chunks_exact_mut(blk_bytes(dt)).enumerate() {
        let d = 0.25 + (bi % 11) as f32 * 0.05;
        match dt {
            DType::Q2K => {
                b[80..82].copy_from_slice(&f16b(d));
                b[82..84].copy_from_slice(&f16b(0.1 + (bi % 5) as f32 * 0.02));
            }
            DType::Q3K => b[108..110].copy_from_slice(&f16b(d)),
            _ => unreachable!(),
        }
    }
    src
}

/// One 32-element sub-block against its activation block, unpacked: two 16-element scale groups.
struct Sub {
    /// Scale common to both groups (Q3_K's block `d`; 1 for Q2_K).
    d: f32,
    scale: [f32; 2],
    dp: [i32; 2],
    /// Q2_K's dequantised min per group; zero for Q3_K.
    min: [f32; 2],
    /// Activation sum per group.
    sum: [i32; 2],
    /// One step of the min (Q2_K's block `dmin`).
    min_step: f32,
}

impl Sub {
    /// The sub-block's value as the kernel computes it, in f32.
    fn value(&self, da: f32) -> f32 {
        let k = self.d * da;
        k * (self.scale[0] * self.dp[0] as f32 + self.scale[1] * self.dp[1] as f32)
            - k * (self.min[0] * self.sum[0] as f32 + self.min[1] * self.sum[1] as f32)
    }

    /// The products the kernel adds as floats, signed, in f64 (exact for f16 scales).
    fn terms(&self, da: f32) -> [f64; 4] {
        let k = f64::from(self.d) * f64::from(da);
        let dp = |g: usize| k * f64::from(self.scale[g]) * f64::from(self.dp[g]);
        let min = |g: usize| -k * f64::from(self.min[g]) * f64::from(self.sum[g]);
        [dp(0), dp(1), min(0), min(1)]
    }
}

/// Host replay of native_mmv_mw.comp's FMT_Q2K mmv_dpsub unpack (exact integer dot per 16-elem
/// scale group).
fn unpack_q2k(w: &[u8], gelem: usize, qa: &[i8], xbase: usize) -> Sub {
    let bd = (gelem / 256) * 84;
    let p0 = gelem % 256;
    let d = f16v(w[bd + 80], w[bd + 81]);
    let dmin = f16v(w[bd + 82], w[bd + 83]);
    let sb0 = w[bd + p0 / 16] as u32;
    let sb1 = w[bd + p0 / 16 + 1] as u32;
    let shift = 2 * ((p0 % 128) / 32);
    let qbase = bd + 16 + 32 * (p0 / 128);
    let (mut dp, mut sum) = ([0i32; 2], [0i32; 2]);
    for e in 0..32 {
        let q = ((w[qbase + e] as u32 >> shift) & 3) as i32;
        let a = qa[xbase + e] as i32;
        dp[e / 16] += q * a;
        sum[e / 16] += a;
    }
    Sub {
        d: 1.0,
        scale: [d * (sb0 & 0xF) as f32, d * (sb1 & 0xF) as f32],
        dp,
        min: [dmin * (sb0 >> 4) as f32, dmin * (sb1 >> 4) as f32],
        sum,
        min_step: dmin,
    }
}

/// Host replay of native_mmv_mw.comp's FMT_Q3K mmv_dpsub unpack.
fn unpack_q3k(w: &[u8], gelem: usize, qa: &[i8], xbase: usize) -> Sub {
    let bd = (gelem / 256) * 110;
    let p0 = gelem % 256;
    let d_all = f16v(w[bd + 108], w[bd + 109]);
    let rd32 = |o: usize| -> u32 { u32::from_le_bytes(w[bd + o..bd + o + 4].try_into().unwrap()) };
    let (a0, a1, a2) = (rd32(96), rd32(100), rd32(104));
    let (k1, k2) = (0x03030303u32, 0x0f0f0f0fu32);
    let aux = [
        (a0 & k2) | ((a2 & k1) << 4),
        (a1 & k2) | (((a2 >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((a2 >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((a2 >> 6) & k1) << 4),
    ];
    let scb = |is: usize| -> i32 {
        let b = ((aux[is >> 2] >> ((is & 3) * 8)) & 0xFF) as i32;
        (if b >= 128 { b - 256 } else { b }) - 32
    };
    let is0 = p0 / 16;
    let n = p0 / 128;
    let jj = (p0 % 128) / 32;
    let shift = 2 * jj;
    let jg = 4 * n + jj;
    let qb = bd + 32 + 32 * n;
    let (mut dp, mut sum) = ([0i32; 2], [0i32; 2]);
    for e in 0..32 {
        let low2 = (w[qb + e] as u32 >> shift) & 3;
        let hbit = (w[bd + e] as u32 >> jg) & 1;
        let q = (low2 | (hbit << 2)) as i32 - 4;
        let a = qa[xbase + e] as i32;
        dp[e / 16] += q * a;
        sum[e / 16] += a;
    }
    Sub {
        d: d_all,
        scale: [scb(is0) as f32, scb(is0 + 1) as f32],
        dp,
        min: [0.0; 2],
        sum,
        min_step: 0.0,
    }
}

fn unpack_q23(dt: DType, w: &[u8], gelem: usize, qa: &[i8], xbase: usize) -> Sub {
    match dt {
        DType::Q2K => unpack_q2k(w, gelem, qa, xbase),
        DType::Q3K => unpack_q3k(w, gelem, qa, xbase),
        _ => unreachable!(),
    }
}

/// Output `o`'s f64 reference and the sum of the sizes of its terms.
fn host_ref(dt: DType, w: &[u8], o: usize, qa: &[i8], dact: &[f32]) -> (f64, f64) {
    let (mut sum, mut size) = (0f64, 0f64);
    for (s, &da) in dact.iter().enumerate() {
        for t in unpack_q23(dt, w, o * qa.len() + s * 32, qa, s * 32).terms(da) {
            sum += t;
            size += t.abs();
        }
    }
    (sum, size)
}

/// Error over the size of the terms. With no terms it is NaN or infinite, and fails.
fn host_score(got: f32, reference: f64, size: f64) -> f64 {
    (f64::from(got) - reference).abs() / size
}

/// Every output of the banks here has nonzero terms. One without says the test's data or its
/// replay is at fault; refused here so that its failing score is not read as the kernel's.
fn assert_terms_exist(refs: &[(f64, f64)]) {
    if let Some(row) = refs
        .iter()
        .position(|&(_, size)| size <= 0.0 || size.is_nan())
    {
        panic!("output {row} has no terms in the host reference");
    }
}

/// The GPU's quantized activation against `host_quant`. The shader's multiply and f16 store may
/// round either way, which moves a code or a scale by one step at most.
fn assert_quantized(qa: &[i8], dact: &[f32], x: &[f32]) {
    let (host_qa, host_dact) = host_quant(x);
    assert_eq!((qa.len(), dact.len()), (host_qa.len(), host_dact.len()));
    for (i, (&gpu, &host)) in qa.iter().zip(&host_qa).enumerate() {
        assert!(
            gpu.abs_diff(host) <= 1,
            "qa[{i}] is {gpu}, the host has {host}"
        );
    }
    let bits = |v: f32| half::f16::from_f32(v).to_bits();
    for (i, (&gpu, &host)) in dact.iter().zip(&host_dact).enumerate() {
        assert!(
            bits(gpu).abs_diff(bits(host)) <= 1,
            "dact[{i}] is {gpu}, the host has {host}"
        );
    }
}

/// The worst-scoring output; a NaN score is kept over every number.
#[derive(Debug, Default)]
struct Worst {
    score: f64,
    row: usize,
    got: f32,
    reference: f64,
    size: f64,
}

fn worst_output(got: &[f32], refs: &[(f64, f64)]) -> Worst {
    assert_eq!(got.len(), refs.len());
    let mut worst = Worst::default();
    for (row, (&g, &(reference, size))) in got.iter().zip(refs).enumerate() {
        let score = host_score(g, reference, size);
        if score > worst.score || score.is_nan() {
            worst = Worst {
                score,
                row,
                got: g,
                reference,
                size,
            };
        }
    }
    worst
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mw_q2k_q3k_match_host_reference() {
    let be = VulkanBackend::new().unwrap();
    println!("mmv_mw_score device={}", be.capabilities().name);
    let xmax = 6144;
    let xs = q23_activation(xmax);
    let x = be.alloc(xmax * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let read_bytes = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };

    let mut worst = 0f64;
    let mut failures = Vec::new();
    for (in_f, out_f, dt) in Q23_SHAPES {
        let src = q23_bank(in_f, out_f, dt);
        let w = be
            .alloc(src.len().next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let nblk = in_f / 32;
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

        for warps in [4u32, 8u32] {
            // An output the dispatch does not write stays NaN and fails.
            be.upload(y.as_ref(), bytemuck::cast_slice(&vec![f32::NAN; out_f]))
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_mw(
                dt,
                warps,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                in_f,
                out_f,
            )
            .unwrap();
            rec.finish().unwrap();

            // Host reference from the GPU's own quantized activation (exact same integers).
            let qa_h: Vec<i8> = read_bytes(qa.as_ref(), in_f)
                .iter()
                .map(|&b| b as i8)
                .collect();
            let dact_h: Vec<f32> = read_bytes(dact.as_ref(), nblk * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16v(c[0], c[1]))
                .collect();
            assert_quantized(&qa_h, &dact_h, &xs[..in_f]);
            let got: Vec<f32> =
                bytemuck::cast_slice::<u8, f32>(&read_bytes(y.as_ref(), out_f * 4)).to_vec();
            let refs: Vec<(f64, f64)> = (0..out_f)
                .map(|o| host_ref(dt, &src, o, &qa_h, &dact_h))
                .collect();
            assert_terms_exist(&refs);
            let cell = worst_output(&got, &refs);
            worst = infr_testkit::nan_max64(worst, cell.score);
            println!(
                "mmv_mw_score {dt:?} in{in_f} out{out_f} W{warps} worst={:.3e} row={}",
                cell.score, cell.row
            );
            // Collected so one run prints every figure.
            if cell.score > Q23_HOST_BOUND || cell.score.is_nan() {
                failures.push(format!(
                    "{dt:?} {in_f}x{out_f} W{warps}: row {} is {} on the GPU, {} on the host, \
                     terms of total size {} (score {:.3e})",
                    cell.row, cell.got, cell.reference, cell.size, cell.score
                ));
            }
        }
    }
    println!("mmv_mw Q2_K/Q3_K vs host int-dot reference: worst score {worst:.3e}");
    assert!(
        failures.is_empty(),
        "mmv_mw diverges from the host reference (bound {Q23_HOST_BOUND:e}):\n{}",
        failures.join("\n")
    );
}

/// A mistake planted in the host stand-in for the kernel.
#[derive(Clone, Copy, Debug)]
enum Plant {
    None,
    /// The named 32-element sub-block is left out.
    DropSub(usize),
    /// The named element of the row is left out.
    DropElem(usize),
    /// The sub-block's first group takes the next sub-block's scale.
    NeighbourScale(usize),
    /// The sub-block's first group is off by one zero-point step: Q2_K's min, Q3_K's sign offset.
    ZeroPoint(usize),
    /// Output `o` reads weight row `o + 1`.
    NextRow,
    /// The sub-block's first group has its integer dot off by one.
    DotSlip(usize),
    /// Q2_K: the sub-block's first group has its activation sum off by one.
    SumSlip(usize),
    /// The named sub-block's value is scaled by `1 + eps`.
    SubGain(usize, f32),
    /// Every output is scaled by `1 + eps`.
    Gain(f32),
}

/// The kernel on the host, in f32: each of `lanes` lanes strides the sub-blocks, then the lane
/// sums are added pairwise (`subgroupAdd`'s order is the implementation's).
fn host_kernel(
    dt: DType,
    w: &[u8],
    o: usize,
    qa: &[i8],
    dact: &[f32],
    lanes: usize,
    plant: Plant,
) -> f32 {
    let in_f = qa.len();
    let mut qa = qa.to_vec();
    if let Plant::DropElem(i) = plant {
        assert_ne!(qa[i], 0, "dropping a zero activation plants nothing");
        qa[i] = 0;
    }
    let row = o + usize::from(matches!(plant, Plant::NextRow));
    let mut acc = vec![0f32; lanes];
    for (s, &da) in dact.iter().enumerate() {
        let gelem = row * in_f + s * 32;
        let mut sub = unpack_q23(dt, w, gelem, &qa, s * 32);
        let mut gain = 1.0;
        match plant {
            Plant::DropSub(p) if p == s => continue,
            Plant::NeighbourScale(p) if p == s => {
                sub.scale[0] = unpack_q23(dt, w, gelem + 32, &qa, s * 32).scale[0];
            }
            Plant::ZeroPoint(p) if p == s => match dt {
                DType::Q2K => sub.min[0] += sub.min_step,
                _ => sub.dp[0] += sub.sum[0],
            },
            Plant::DotSlip(p) if p == s => sub.dp[0] += 1,
            Plant::SumSlip(p) if p == s => sub.sum[0] += 1,
            Plant::SubGain(p, eps) if p == s => gain += eps,
            _ => {}
        }
        acc[s % lanes] += sub.value(da) * gain;
    }
    let mut n = lanes;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            acc[i] = acc[2 * i] + acc[2 * i + 1];
        }
    }
    match plant {
        Plant::Gain(eps) => acc[0] * (1.0 + eps),
        _ => acc[0],
    }
}

/// `quant_q8` on the host: symmetric int8 per 32-element block, its scale stored as f16.
fn host_quant(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut qa = Vec::with_capacity(x.len());
    let mut dact = Vec::with_capacity(x.len() / 32);
    for block in x.as_chunks::<32>().0 {
        let amax = block.iter().fold(0f32, |m, a| m.max(a.abs()));
        let d = amax / 127.0;
        let inv = if amax > 0.0 { 1.0 / d } else { 0.0 };
        qa.extend(
            block
                .iter()
                .map(|a| (a * inv).round_ties_even().clamp(-127.0, 127.0) as i8),
        );
        dact.push(half::f16::from_f32(d).to_f32());
    }
    (qa, dact)
}

#[test]
fn the_q2k_q3k_host_score_fails_on_planted_mistakes_and_passes_tree_reductions() {
    // The first rows of each GPU shape: enough to meet every planted mistake.
    const ROWS: usize = 256;
    // The relative rounding of an f16 store, what a scale kept in f16 once too often would cost.
    const F16_ROUNDING: f32 = 1.0 / 2048.0;
    for (in_f, out_f, dt) in Q23_SHAPES {
        // The other shapes repeat these rows.
        if out_f != 2048 {
            continue;
        }
        // One spare row for `Plant::NextRow`.
        let src = q23_bank(in_f, ROWS + 1, dt);
        let (qa, dact) = host_quant(&q23_activation(in_f));
        let refs: Vec<(f64, f64)> = (0..ROWS)
            .map(|o| host_ref(dt, &src, o, &qa, &dact))
            .collect();
        assert_terms_exist(&refs);
        let mut plants = vec![
            Plant::DropSub(17),
            Plant::DropSub(in_f / 32 - 1),
            Plant::DropElem(17 * 32 + 5),
            Plant::DropElem(in_f - 1),
            Plant::NeighbourScale(17),
            Plant::ZeroPoint(17),
            Plant::NextRow,
            Plant::DotSlip(17),
            Plant::SubGain(17, F16_ROUNDING),
            // On the whole output: just past a 2e-3 error relative to the output itself.
            Plant::Gain(2.2e-3),
        ];
        if dt == DType::Q2K {
            plants.push(Plant::SumSlip(17));
        }
        // The subgroup widths the kernel is built for.
        for lanes in [16, 32] {
            let score = |plant| {
                let got: Vec<f32> = (0..ROWS)
                    .map(|o| host_kernel(dt, &src, o, &qa, &dact, lanes, plant))
                    .collect();
                worst_output(&got, &refs).score
            };
            let clean = score(Plant::None);
            assert!(
                clean <= Q23_HOST_BOUND,
                "{dt:?} in{in_f} {lanes} lanes: the unmistaken kernel scores {clean:.3e}"
            );
            for &plant in &plants {
                let s = score(plant);
                println!("{dt:?} in{in_f} {lanes} lanes {plant:?}: {s:.3e} (clean {clean:.3e})");
                assert!(
                    s > Q23_HOST_BOUND,
                    "{dt:?} in{in_f} {lanes} lanes: {plant:?} passes with score {s:.3e}"
                );
            }
        }
    }
}

/// Why the score divides by the terms and not by the output: here the terms cancel to nearly
/// nothing, and the order of the additions alone moves the result by more than a relative bound:
/// at 32 lanes, that is (at 16 the two sums come out identical).
#[test]
fn a_cancelling_output_fails_a_relative_bound_on_the_unmistaken_kernel() {
    // In the Q2_K 2048x6145 bank.
    const ROW: usize = 2688;
    let (in_f, dt) = (2048, DType::Q2K);
    let src = q23_bank(in_f, ROW + 1, dt);
    let (qa, dact) = host_quant(&q23_activation(in_f));
    let (reference, size) = host_ref(dt, &src, ROW, &qa, &dact);
    assert!(reference.abs() < 1e-5 * size, "{reference} over {size}");
    let in_order: f32 = (0..in_f / 32)
        .map(|s| unpack_q23(dt, &src, ROW * in_f + s * 32, &qa, s * 32).value(dact[s]))
        .sum();
    let got = host_kernel(dt, &src, ROW, &qa, &dact, 32, Plant::None);
    let relative = (got - in_order).abs() / got.abs().max(in_order.abs());
    assert!(relative > 2e-3, "{got} against {in_order}");
    assert!(host_score(got, reference, size) <= Q23_HOST_BOUND);
}

#[test]
fn the_host_score_keeps_a_nan_output_as_the_worst() {
    let refs = [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)];
    let worst = worst_output(&[1.0, f32::NAN, 2.0], &refs);
    assert!(worst.score.is_nan() && worst.row == 1, "{worst:?}");
}

#[test]
#[should_panic(expected = "qa[")]
fn the_quantizer_guard_refuses_zeroed_codes() {
    let x = q23_activation(2048);
    let (qa, dact) = host_quant(&x);
    assert_quantized(&vec![0; qa.len()], &dact, &x);
}

#[test]
#[should_panic(expected = "qa[100]")]
fn the_quantizer_guard_refuses_a_code_two_steps_off() {
    let x = q23_activation(2048);
    let (mut qa, dact) = host_quant(&x);
    qa[100] += if qa[100] > 0 { -2 } else { 2 };
    assert_quantized(&qa, &dact, &x);
}

#[test]
#[should_panic(expected = "dact[7]")]
fn the_quantizer_guard_refuses_a_block_scale_two_steps_off() {
    let x = q23_activation(2048);
    let (qa, mut dact) = host_quant(&x);
    dact[7] = half::f16::from_bits(half::f16::from_f32(dact[7]).to_bits() + 2).to_f32();
    assert_quantized(&qa, &dact, &x);
}

// ── Q5_K host-reference parity (NEW int8 arm — previously no int8 kernel in either stream) ──────
// Q5_K has no `native_mmv` (64-thread tree) twin either, so the reference is the same host-emulation
// technique as Q2_K/Q3_K above: replay `native_mmv_mw.comp`'s FMT_Q5K `mmv_dpsub` byte-at-a-time in
// Rust against the GPU's own quant_q8 outputs (qa/dact/sact read back), independent of the shader's
// word-parallel u32 unpack (a from-scratch re-derivation of the block_q5_K bit layout — 4-bit `qs`
// nibble + a 5th bit from a `qh` plane shared across all 8 sub-blocks, same 6-bit packed scale/min
// as Q4_K — not a copy of the GLSL). Unlike Q2_K/Q3_K, Q5_K's `mmv_dpsub` DOES need the min term,
// so (unlike those two) this reads `sact` back from the GPU rather than recomputing per-block
// sums — same shape as Q4_K's `f0*da*dp - f1*sa` accumulation.

/// Host replay of `native_mmv_mw.comp`'s Q4_K/Q5_K-shared 6-bit scale/min unpack (`wb_k4` in GLSL).
fn k4_host(i: usize, sb: usize, w: &[u8]) -> (u32, u32) {
    if i < 4 {
        (w[sb + i] as u32 & 63, w[sb + i + 4] as u32 & 63)
    } else {
        let sc = (w[sb + i + 4] as u32 & 0xF) | ((w[sb + i - 4] as u32 >> 6) << 4);
        let mn = (w[sb + i + 4] as u32 >> 4) | ((w[sb + i] as u32 >> 6) << 4);
        (sc, mn)
    }
}

/// Host replay of `native_mmv_mw.comp`'s FMT_Q5K mmv_dpsub. Block layout: [f16 d][f16 dmin][u8
/// scales[12]][u8 qh[32]][u8 qs[128]] = 176 bytes, 256 elements — `qh` is one shared 32-byte plane
/// for the whole super-block, bit `sub` (0..7) selects the 5th bit for sub-block `sub`.
fn dpsub_q5k(w: &[u8], gelem: usize, qa: &[i8], xbase: usize, da: f32, sa: f32) -> f32 {
    let bd = (gelem / 256) * 176;
    let sub = (gelem / 32) & 7;
    let d = f16v(w[bd], w[bd + 1]);
    let dmin = f16v(w[bd + 2], w[bd + 3]);
    let (sc, mn) = k4_host(sub, bd + 4, w);
    let dl = d * sc as f32;
    let mm = dmin * mn as f32;
    let qlbase = bd + 48 + (sub / 2) * 32;
    let qhbase = bd + 16;
    let mut dp = 0i32;
    for e in 0..32 {
        let ql_byte = w[qlbase + e] as u32;
        let qh_byte = w[qhbase + e] as u32;
        let nib = if sub.is_multiple_of(2) {
            ql_byte & 0xF
        } else {
            ql_byte >> 4
        };
        let bit = (qh_byte >> sub) & 1;
        let q = (nib | (bit << 4)) as i32;
        let a = qa[xbase + e] as i32;
        dp += q * a;
    }
    dl * da * dp as f32 - mm * sa
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mw_q5k_match_host_reference() {
    let be = VulkanBackend::new().unwrap();
    // Same shapes as the Q2_K/Q3_K reference test (projection-band + lm_head-ish, odd out_f
    // exercises the tail-workgroup guard).
    let shapes = [(2048usize, 2048usize), (6144, 2048), (2048, 6145)];
    let blk = 176usize;
    let xmax = 6144;
    let xs: Vec<f32> = (0..xmax)
        .map(|i| ((i % 89) as f32 - 44.0) * 0.011 + ((i % 7) as f32) * 0.003)
        .collect();
    let x = be.alloc(xmax * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let read_bytes = |b: &dyn infr_core::backend::Buffer, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        be.download(b, &mut out).unwrap();
        out
    };

    let mut worst = 0f32;
    for (in_f, out_f) in shapes {
        let nblocks = in_f * out_f / 256;
        let wbytes = nblocks * blk;
        // Aperiodic random bank (multiplicative hash), then patch each block's f16 d/dmin to sane,
        // block-varying values — same aperiodicity discipline as the Q2_K/Q3_K test (the Q6_K mmq
        // lesson: a periodic input can hide a nibble-map transposition bug).
        let mut src: Vec<u8> = (0..wbytes)
            .map(|i| ((i as u32).wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        for (bi, b) in src.chunks_exact_mut(blk).enumerate() {
            let d = 0.2 + (bi % 11) as f32 * 0.04;
            let dmin = 0.05 + (bi % 5) as f32 * 0.015;
            b[0..2].copy_from_slice(&f16b(d));
            b[2..4].copy_from_slice(&f16b(dmin));
        }
        let w = be
            .alloc(wbytes.next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let nblk = in_f / 32;
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();

        for warps in [4u32, 8u32] {
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_mw(
                DType::Q5K,
                warps,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                in_f,
                out_f,
            )
            .unwrap();
            rec.finish().unwrap();

            let qa_h: Vec<i8> = read_bytes(qa.as_ref(), in_f)
                .iter()
                .map(|&b| b as i8)
                .collect();
            let dact_h: Vec<f32> = read_bytes(dact.as_ref(), nblk * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16v(c[0], c[1]))
                .collect();
            // `sact` holds each block's int8 code sum; its activation sum is that times `dact`.
            let sact_h: Vec<f32> = read_bytes(sact.as_ref(), nblk * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .zip(&dact_h)
                .map(|(c, &d)| d * f32::from(i16::from_le_bytes(*c)))
                .collect();
            let got: Vec<f32> =
                bytemuck::cast_slice::<u8, f32>(&read_bytes(y.as_ref(), out_f * 4)).to_vec();
            // Accumulate the per-superblock host reference in f64: Q5_K's 6-bit scale (up to 63)
            // and 5-bit quant (up to 31) make individual dp4a terms an order of magnitude larger
            // than Q2_K/Q3_K's (4-bit scale / 2-3-bit quant), so this adversarial random-byte
            // weight bank produces heavy cross-term cancellation at large in_f (192 superblocks) —
            // an f32 flat-order host sum picked up ~4e-3 rel error purely from summation-order
            // reassociation (confirmed against the GPU's own f32 result, which sits CLOSER to the
            // f64 value than the naive-order f32 host sum does — i.e. the kernel is fine, the f32
            // host replay just isn't a tight enough oracle at this magnitude). f64 accumulation
            // removes that ambiguity.
            //
            // Mixed abs/rel metric, same shape as `mmv_mw_matches_native_mmv`'s (which hit the
            // identical class on lm_head's near-zero outputs): the in2048/out6145 shape's o=3972
            // is a genuine cancellation zero (g=0.006592 vs host 0.006805, |diff|=2.1e-4 — the
            // *neighboring* outputs o=3970..3974, magnitude 3.8e3..1.4e4, agree to 6 significant
            // figures), which a pure-relative metric reads as a false 3.1e-2 "error". A 5e-4
            // absolute floor covers that residue; genuinely wrong math would be orders of
            // magnitude above it.
            let mut mr = 0f32;
            for (o, &g) in got.iter().enumerate().take(out_f) {
                let mut acc = 0f64;
                for (s, (&da, &sa)) in dact_h.iter().zip(&sact_h).enumerate().take(nblk) {
                    let gelem = o * in_f + s * 32;
                    acc += dpsub_q5k(&src, gelem, &qa_h, s * 32, da, sa) as f64;
                }
                let acc = acc as f32;
                let e = infr_testkit::nan_max((g - acc).abs() - 5e-4, 0.0)
                    / (g.abs().max(acc.abs()) + 1e-6);
                if e > mr || e.is_nan() {
                    mr = e;
                }
            }
            worst = worst.max(mr);
            println!("  Q5K in{in_f} out{out_f} W{warps}: max rel err vs host {mr:.2e}");
            assert!(
                mr < 5e-3,
                "Q5K {in_f}x{out_f} W{warps}: mmv_mw diverges from host reference ({mr:.2e})"
            );
        }
    }
    println!("mmv_mw Q5_K == host int-dot reference (worst {worst:.2e})");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mw_q2k_q3k_same_dispatch_deterministic() {
    let be = VulkanBackend::new().unwrap();
    let (in_f, out_f) = (2048usize, 2048usize);
    let xs: Vec<f32> = (0..in_f)
        .map(|i| ((i % 61) as f32 - 30.0) * 0.013)
        .collect();
    let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    for dt in [DType::Q2K, DType::Q3K, DType::Q5K] {
        let blk = match dt {
            DType::Q2K => 84,
            DType::Q3K => 110,
            DType::Q5K => 176,
            _ => unreachable!(),
        };
        let wbytes = in_f * out_f / 256 * blk;
        let mut src: Vec<u8> = (0..wbytes)
            .map(|i| ((i as u32).wrapping_mul(0x9E3779B1) >> 23) as u8)
            .collect();
        for b in src.chunks_exact_mut(blk) {
            match dt {
                DType::Q2K => {
                    b[80..82].copy_from_slice(&f16b(0.5));
                    b[82..84].copy_from_slice(&f16b(0.125));
                }
                DType::Q3K => b[108..110].copy_from_slice(&f16b(0.5)),
                DType::Q5K => {
                    b[0..2].copy_from_slice(&f16b(0.5));
                    b[2..4].copy_from_slice(&f16b(0.125));
                }
                _ => unreachable!(),
            }
        }
        let w = be
            .alloc(wbytes.next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &src).unwrap();
        let nblk = in_f / 32;
        let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
        let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
        let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let mut runs: Vec<Vec<u8>> = Vec::new();
        for _ in 0..3 {
            let rec = be.recorder().unwrap();
            rec.quant_q8(
                x.as_ref(),
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_mw(
                dt,
                8,
                w.as_ref(),
                0,
                qa.as_ref(),
                dact.as_ref(),
                sact.as_ref(),
                None,
                y.as_ref(),
                in_f,
                out_f,
            )
            .unwrap();
            rec.finish().unwrap();
            let mut out = vec![0u8; out_f * 4];
            be.download(y.as_ref(), &mut out).unwrap();
            runs.push(out);
        }
        assert!(
            runs[0] == runs[1] && runs[1] == runs[2],
            "{dt:?}: same-dispatch mmv_mw output differs across replays"
        );
        println!("  {dt:?}: 3x same-dispatch bit-identical");
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mmv_mw_unsupported_dtype_returns_error() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    let (in_f, out_f) = (256usize, 8usize);
    let nblk = in_f / 32;
    let w = be.alloc(in_f * out_f * 4, BufferUsage::Weights).unwrap();
    let qa = be.alloc(in_f, BufferUsage::Activations).unwrap();
    let dact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let sact = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let addr = w.device_addr().unwrap();

    let rec = be.recorder().unwrap();
    let err = rec
        .linear_mmv_mw_at(
            DType::F32,
            4,
            addr,
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            None,
            y.as_ref(),
            in_f,
            out_f,
        )
        .expect_err("unsupported dtype F32 must return Err instead of panicking");
    assert!(
        matches!(err, infr_core::Error::Backend(ref msg) if msg.contains("no native_mmv_mw SPIR-V")),
        "expected Error::Backend mentioning missing SPIR-V, got: {err:?}"
    );
    let err_w = rec
        .linear_mmv_mw(
            DType::Q5K,
            1,
            w.as_ref(),
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            None,
            y.as_ref(),
            in_f,
            out_f,
        )
        .expect_err("unsupported warps=1 for Q5K must return Err instead of panicking");
    assert!(
        matches!(err_w, infr_core::Error::Backend(ref msg) if msg.contains("no native_mmv_mw SPIR-V")),
        "expected Error::Backend mentioning missing SPIR-V, got: {err_w:?}"
    );
    assert!(
        qa.device_addr().is_none(),
        "Activations buffer must lack a BDA device address"
    );
    let err_bda = rec
        .linear_mmv_mw(
            DType::Q5K,
            4,
            qa.as_ref(),
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            None,
            y.as_ref(),
            in_f,
            out_f,
        )
        .expect_err("non-BDA weight buffer must return Err instead of panicking");
    assert!(
        matches!(err_bda, infr_core::Error::Backend(ref msg) if msg.contains("BDA device address")),
        "expected Error::Backend mentioning missing BDA device address, got: {err_bda:?}"
    );
    let err_k = rec
        .linear_mmv_mw(
            DType::Q5K,
            4,
            w.as_ref(),
            0,
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            None,
            y.as_ref(),
            8,
            out_f,
        )
        .expect_err("a width off the 32-element grid must return Err");
    assert!(
        matches!(err_k, infr_core::Error::Backend(ref msg) if msg.contains("got in_f=8")),
        "expected Error::Backend naming the width, got: {err_k:?}"
    );
    rec.discard().unwrap();
}
