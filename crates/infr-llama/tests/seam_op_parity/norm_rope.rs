//! RMS and layer norms, QK-norm and RoPE.

use super::*;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn qknorm_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    // per-head rmsnorm over head_dim (qwen35 ssm_norm, applied to the DeltaNet output).
    let (rows, n_head, head_dim) = (2usize, 4usize, 16usize);
    let mut g = Graph::new();
    let x = g.input(f32d(rows * n_head * head_dim));
    let w = g.weight(f32d(head_dim));
    let dst = g.output(f32d(rows * n_head * head_dim));
    g.push(Op::QkNorm {
        x,
        weight: Some(w),
        dst,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        eps: 1e-6,
        x_stride: 0,
    });
    let xi = synth(rows * n_head * head_dim, 4);
    let wi = synth(head_dim, 5)
        .iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let c = run(
        &cpu,
        &g,
        &[(x, &xi)],
        &[(w, &wi)],
        dst,
        rows * n_head * head_dim,
    );
    let v = run(
        &vk,
        &g,
        &[(x, &xi)],
        &[(w, &wi)],
        dst,
        rows * n_head * head_dim,
    );
    println!("QkNorm max_err={:e}", maxerr(&c, &v));
    assert!(maxerr(&c, &v) < 1e-3, "QkNorm diverges");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn qknormrope_parity_qwen35_dims() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    // qwen35 attention: head_dim=256, PARTIAL rope (rope_dim=64), batched rows>1.
    let (rows, nh, hd, rope_dim) = (15usize, 4usize, 256usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(f32d(rows * nh * hd));
    let w = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let dst = g.output(f32d(rows * nh * hd));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta: 1e7,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let xi = synth(rows * nh * hd, 4);
    let wi = synth(hd, 5).iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let posv: Vec<i32> = (0..rows as i32).collect();
    // positions are I32; upload the raw bytes as if f32 (same 4-byte width) via a tiny inline run.
    let run256 = |be: &dyn Backend| -> Vec<f32> {
        let plan = be.compile(&g).unwrap();
        let xb = be.alloc(xi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&xi)).unwrap();
        let wb = be.alloc(wi.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let pb = be.alloc(posv.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(pb.as_ref(), bytemuck::cast_slice(&posv)).unwrap();
        let ob = be.alloc(xi.len() * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref());
        b.bind(w, wb.as_ref());
        b.bind(pos, pb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut o = vec![0f32; xi.len()];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };
    let c = run256(&cpu);
    let v = run256(&vk);
    let nan = v.iter().any(|x| x.is_nan());
    println!(
        "QkNormRope(qwen35 hd=256,rope=64) max_err={:e} vulkan_nan={nan}",
        maxerr(&c, &v)
    );
    // NOTE: qk_norm_rope writes f16 into `dst`; declaring `dst` f32 above reads f16-packed bytes as
    // f32 → nominal max_err is huge (expected). The DECISIVE test is
    // `attention_reads_the_f16_q_that_qk_norm_rope_writes` below, which chains QkNormRope→Attention
    // exactly as the seam does (f16 producer→consumer, f32 out).
    let _ = (nan, c, v);
}

/// The REAL qwen35 attention handshake: QkNormRope (writes f16 q) → Attention (reads f16 q, f16 KV
/// cache, writes f32 o). Reproduces the exact producer→consumer dtype flow at qwen35 dims (hd=256,
/// PARTIAL rope=64, GQA nh=4/nkv=2, BATCHED rows>1). Output is f32 → clean CPU-vs-Vulkan
/// comparison.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_reads_the_f16_q_that_qk_norm_rope_writes() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, nkv, hd, rope_dim) = (15usize, 4usize, 2usize, 256usize, 64usize);
    let kv_len = rows; // pos=0, causal: query ti attends keys [0, ti]
    let mut g = Graph::new();
    let x = g.input(f32d(rows * nh * hd));
    let qw = g.weight(f32d(hd));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let kc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![kv_len * nkv * hd], DType::F16));
    let qa = g.internal(f32d(rows * nh * hd));
    let dst = g.output(f32d(rows * nh * hd));
    g.push(Op::QkNormRope {
        x,
        weight: qw,
        positions: pos,
        dst: qa,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta: 1e7,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let xi = synth(rows * nh * hd, 4);
    let wi = synth(hd, 5).iter().map(|v| v + 1.0).collect::<Vec<_>>();
    let posv: Vec<i32> = (0..rows as i32).collect();
    // f16 KV cache (as the seam's WriteKv produces).
    let f16b = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    };
    let kf = f16b(&synth(kv_len * nkv * hd, 8));
    let vf = f16b(&synth(kv_len * nkv * hd, 9));
    let runner = |be: &dyn Backend| -> Vec<f32> {
        let plan = be.compile(&g).unwrap();
        let xb = be.alloc(xi.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&xi)).unwrap();
        let wb = be.alloc(wi.len() * 4, BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), bytemuck::cast_slice(&wi)).unwrap();
        let pb = be.alloc(posv.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(pb.as_ref(), bytemuck::cast_slice(&posv)).unwrap();
        let kb = be.alloc(kf.len(), BufferUsage::Activations).unwrap();
        be.upload(kb.as_ref(), &kf).unwrap();
        let vb = be.alloc(vf.len(), BufferUsage::Activations).unwrap();
        be.upload(vb.as_ref(), &vf).unwrap();
        let ob = be.alloc(xi.len() * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(x, xb.as_ref());
        b.bind(qw, wb.as_ref());
        b.bind(pos, pb.as_ref());
        b.bind(kc, kb.as_ref());
        b.bind(vc, vb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).unwrap();
        let mut o = vec![0f32; xi.len()];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };
    let c = runner(&cpu);
    let v = runner(&vk);
    let nan = v.iter().any(|x| x.is_nan());
    println!(
        "QkNormRope→Attention(qwen35) max_err={:e} vulkan_nan={nan}",
        maxerr(&c, &v)
    );
    assert!(!nan && maxerr(&c, &v) < 5e-2, "qwen35 attn chain diverges");
}

/// Mean-centred LayerNorm reference, written from the DEFINITION rather than transcribed from any
/// backend: per row subtract the row mean, divide by `sqrt(var + eps)`, scale by `weight`, add
/// `bias`. `var` is the population (biased) variance — `Σ(x-mean)²` over `dim`, not `dim-1` — and
/// `eps` is added to the variance BEFORE the square root. Those two are what llama.cpp's
/// `ggml_compute_forward_norm_f32` pins down and where a plausible-looking variant is a silent
/// precision bug, so the reference states them explicitly; the accumulation runs in f64 so it is
/// an accuracy oracle for the CPU kernel too, not just a shape check. The Vulkan kernel is held to
/// its own f64 reference and bound by `infr-vulkan`'s per-kernel harness (`kernel_precision`'s
/// `norm` family), on these same two rows.
fn layernorm_ref(x: &[f32], w: &[f32], b: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().map(|v| *v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|v| (*v as f64 - mean) * (*v as f64 - mean))
            .sum::<f64>()
            / dim as f64;
        let sd = (var + eps as f64).sqrt();
        for c in 0..dim {
            out[r * dim + c] = (((row[c] as f64 - mean) / sd) as f32) * w[c] + b[c];
        }
    }
    out
}

/// Input rows chosen so the two things that make a mean-centred norm different are OBSERVABLE:
///
/// * row 0 — mean ≈ 20 with a spread of ≈ ±2, so an RMS norm (which never subtracts the mean)
///   divides by ≈ 20 where LayerNorm divides by ≈ 1.2 and the numerator differs entirely. A test
///   whose rows were already zero-mean would pass against `Op::RmsNorm`.
/// * row 1 — `0.5 ± 1/1024`, i.e. `var ≈ 9.54e-7` against `eps = 1e-6`: the two are the same
///   order, so eps INSIDE the sqrt (`1/sqrt(var+eps)` ≈ 715) and eps outside it
///   (`1/(sqrt(var)+eps)` ≈ 1023) disagree by 43% and the row decides between them.
///
/// The rest are ordinary mixed-sign rows. Callers pass a `dim` that is not a multiple of either
/// GPU reduction width (256 threads on Vulkan, 32 lanes on Metal) so the strided loops' tail runs.
fn layernorm_rows(rows: usize, dim: usize) -> Vec<f32> {
    let mut v = vec![0f32; rows * dim];
    for r in 0..rows {
        for c in 0..dim {
            v[r * dim + c] = match r {
                0 => 20.0 + (((c * 7) % 13) as f32 - 6.0) * 0.3,
                1 => 0.5 + (if c % 2 == 0 { 1.0 } else { -1.0 }) / 1024.0,
                _ => (((c * 13 + r * 5) % 29) as f32 - 14.0) * 0.05,
            };
        }
    }
    v
}

/// `Op::LayerNorm` (deepseek32's `indexer_k_norm`, the DeepSeek family's only non-RMS norm):
/// CPU backend vs the hand-written reference above. `dim = 300` is a multiple of neither 256 (the
/// Vulkan workgroup) nor 32 (the Metal simdgroup), so the GPU reductions would run a partial tail
/// iteration; the Vulkan kernel's check is the per-kernel harness's (`layernorm_ref`'s doc).
#[test]
fn layernorm_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, dim) = (7usize, 300usize);
    let eps = 1e-6f32; // deepseek32's hardcoded f_norm_eps

    let mut g = Graph::new();
    let x = g.input(f32d(rows * dim));
    let w = g.weight(f32d(dim));
    let b = g.weight(f32d(dim));
    let dst = g.output(f32d(rows * dim));
    g.push(Op::LayerNorm {
        x,
        weight: w,
        bias: b,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps,
    });

    let xi = layernorm_rows(rows, dim);
    let wi = synth(dim, 3);
    let bi = synth(dim, 17);
    let ins = [(x, &xi[..])];
    let ws = [(w, &wi[..]), (b, &bi[..])];

    let c = run(&cpu, &g, &ins, &ws, dst, rows * dim);
    let reference = layernorm_ref(&xi, &wi, &bi, rows, dim, eps);
    println!("LayerNorm cpu-vs-ref max_err={:e}", maxerr(&c, &reference));

    // Assert PER ROW, not on the whole-tensor max: a single number hides which case broke, and
    // the mean-far-from-zero row (0) and the var≈eps row (1) are the two this test exists for.
    // The per-row maxima cover every element, so there is no separate whole-tensor assert.
    for r in 0..rows {
        let (lo, hi) = (r * dim, (r + 1) * dim);
        let e = maxerr(&c[lo..hi], &reference[lo..hi]);
        println!("  row {r} cpu-vs-ref max_err={e:e}");
        assert!(e < 1e-4, "LayerNorm row {r} diverges: max_err={e:e}");
    }
}

// ── Op::Rope with the llama3 `rope_freqs.weight` divisors (llama / llama4) ──────────────────

/// llama.cpp's `ggml_compute_forward_rope_f32` for a NORM rope at `ext_factor = 0`,
/// `freq_scale = 1`, `attn_factor = 1` (what `llama.cpp`'s llama/llama4 builders pass for a llama3
/// checkpoint), transcribed in f64: `ggml_rope_cache_init` walks `theta` from the position and
/// multiplies it by `theta_scale = base^(-2/n_dims)` after every pair; pair `i0/2` divides its
/// `theta` by `freq_factors[i0/2]` (`theta_extrap = theta / ff`) before `rope_yarn` takes the
/// cosine and sine; `rotate_pairs` with `n_offset = 1` rotates `(i0, i0 + 1)`.
fn ggml_rope_norm_f64(
    x: &[f32],
    pos: i64,
    n_head: usize,
    head_dim: usize,
    n_dims: usize,
    freq_base: f64,
    freq_factors: &[f32],
) -> Vec<f64> {
    let mut out: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let theta_scale = freq_base.powf(-2.0 / n_dims as f64);
    for h in 0..n_head {
        let b = h * head_dim;
        let mut theta = pos as f64;
        for i0 in (0..n_dims).step_by(2) {
            let theta_extrap = theta / freq_factors[i0 / 2] as f64;
            let (s, c) = theta_extrap.sin_cos();
            let (x0, x1) = (x[b + i0] as f64, x[b + i0 + 1] as f64);
            out[b + i0] = x0 * c - x1 * s;
            out[b + i0 + 1] = x0 * s + x1 * c;
            theta *= theta_scale;
        }
    }
    out
}

/// The `rope_freqs.weight` a llama3 checkpoint carries: `conversion/llama.py`'s
/// `generate_extra_tensors` at Llama 3.1's `rope_scaling` (factor 8, low/high frequency factors 1
/// and 4, original context 8192).
fn llama3_rope_freqs(n_dims: usize, base: f64) -> Vec<f32> {
    let (factor, low, high, old_ctx) = (8.0f64, 1.0f64, 4.0f64, 8192.0f64);
    let (low_wavelen, high_wavelen) = (old_ctx / low, old_ctx / high);
    (0..n_dims / 2)
        .map(|p| {
            let freq = 1.0 / base.powf((2 * p) as f64 / n_dims as f64);
            let wavelen = std::f64::consts::TAU / freq;
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                factor as f32
            } else {
                let smooth = (old_ctx / wavelen - low) / (high - low);
                (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
            }
        })
        .collect()
}

/// `Op::Rope` with `freq_factors` writing the f16 q/k scratch — the shape the llama/llama4 seam
/// emits — against the f64 transcription of ggml's rope above, at positions from 0 to past
/// Llama 3.1's 128k window, on CPU and Vulkan.
///
/// The tolerance is the f32 angle's own rounding (an angle of `θ` radians is only known to
/// `θ·ε`, which at the largest position here dwarfs every other error) plus the f16 store. The
/// factors move the low-frequency pairs' angles by up to 7/8 of themselves, so the same rotation
/// WITHOUT them must miss the reference by far more than that tolerance — asserted too, so the
/// test cannot pass on a backend that drops the divisors.
#[test]
fn rope_freq_factors_match_ggml_at_long_positions() {
    let (n_head, head_dim, rope_dim) = (2usize, 64usize, 64usize);
    let base = 500000.0f64;
    let ff = llama3_rope_freqs(rope_dim, base);
    assert!(
        ff.iter().any(|&f| f > 1.0) && ff.contains(&1.0),
        "the factor profile must mix scaled and unscaled pairs: {ff:?}"
    );
    let rows = 2usize;
    let row = n_head * head_dim;
    let xi = synth(rows * row, 29);
    let mut backends: Vec<Box<dyn Backend>> = vec![Box::new(infr_cpu::CpuBackend::new())];
    if let Some(vk) = gpu() {
        backends.push(Box::new(vk));
    }
    for be in &backends {
        let f16_store = be.name() != "cpu";
        for p0 in [0i32, 1, 7, 4095, 8191, 65535, 131070] {
            let positions = [p0, p0 + 1];
            let run_one = |with_ff: bool| -> Vec<f32> {
                let mut g = Graph::new();
                let x = g.input(f32d(rows * row));
                let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
                let ffid = g.input(f32d(ff.len()));
                let dst = g.output(TensorDesc::new(vec![rows * row], DType::F16));
                g.push(Op::Rope {
                    x,
                    positions: pos,
                    dst,
                    rows: rows as u32,
                    n_head: n_head as u32,
                    head_dim: head_dim as u32,
                    rope_dim: rope_dim as u32,
                    theta: base as f32,
                    freq_factors: with_ff.then_some(ffid),
                    x_stride: 0,
                    neox: false,
                    backward: false,
                    x_off: 0,
                    bias: None,
                });
                let plan = be.compile(&g).unwrap();
                let up = |data: &[u8]| {
                    let b = be.alloc(data.len(), BufferUsage::Activations).unwrap();
                    be.upload(b.as_ref(), data).unwrap();
                    b
                };
                let xb = up(bytemuck::cast_slice(&xi));
                let pb = up(bytemuck::cast_slice(&positions));
                let fb = up(bytemuck::cast_slice(&ff));
                // The CPU reference keeps every buffer as f32; Vulkan stores the declared f16.
                let elem = if f16_store { 2 } else { 4 };
                let ob = be.alloc(rows * row * elem, BufferUsage::Readback).unwrap();
                let mut b = Bindings::new();
                b.bind(x, xb.as_ref());
                b.bind(pos, pb.as_ref());
                b.bind(ffid, fb.as_ref());
                b.bind(dst, ob.as_ref());
                be.execute(plan.as_ref(), &b).unwrap();
                let mut bytes = vec![0u8; rows * row * elem];
                be.download(ob.as_ref(), &mut bytes).unwrap();
                if f16_store {
                    bytemuck::cast_slice::<u8, u16>(&bytes)
                        .iter()
                        .map(|&h| half::f16::from_bits(h).to_f32())
                        .collect()
                } else {
                    bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
                }
            };
            let (got, plain) = (run_one(true), run_one(false));
            let (mut worst, mut plain_miss) = (0f64, 0f64);
            for (r, &p) in positions.iter().enumerate() {
                let xr = &xi[r * row..(r + 1) * row];
                let want = ggml_rope_norm_f64(xr, p as i64, n_head, head_dim, rope_dim, base, &ff);
                for h in 0..n_head {
                    for i0 in (0..rope_dim).step_by(2) {
                        let ang = p as f64 * base.powf(-(i0 as f64) / rope_dim as f64)
                            / ff[i0 / 2] as f64;
                        let b = h * head_dim + i0;
                        let mag = (xr[b] as f64).abs() + (xr[b + 1] as f64).abs();
                        let tol = mag * (16.0 * ang * f32::EPSILON as f64 + 1e-3) + 1e-6;
                        for i in [b, b + 1] {
                            let e = (got[r * row + i] as f64 - want[i]).abs();
                            worst = nan_max64(worst, e / tol);
                            let miss = (plain[r * row + i] as f64 - want[i]).abs();
                            plain_miss = nan_max64(plain_miss, miss / tol);
                        }
                    }
                }
            }
            println!(
                "Rope+ff {} pos {p0}: worst err/tol {worst:.3}, without ff {plain_miss:.1}",
                be.name()
            );
            assert!(
                worst <= 1.0,
                "{} rope with freq_factors at position {p0} misses ggml by {worst:.3}x tolerance",
                be.name()
            );
            if p0 >= 4095 {
                assert!(
                    plain_miss > 10.0,
                    "{} at position {p0}: dropping the factors stays within {plain_miss:.1}x \
                     tolerance, so this comparison cannot see them",
                    be.name()
                );
            }
        }
    }
}

// ── Op::Rope's NEOX pairing (deepseek32's lightning indexer) ─────────────────────────────────

/// Hand-written reference for one `Op::Rope` dispatch, from the DEFINITION of the two rope types
/// (llama.cpp `ggml_compute_forward_rope_f32`'s `is_neox` fork), not transcribed from the CPU arm.
///
/// Pair `p` (of `rope_dim/2`) rotates by `position * theta^(-2p/rope_dim)`, DIVIDED by `ff[p]` when
/// YaRN freq_factors are present; the two elements it rotates are `(2p, 2p+1)` for NORM and
/// `(p, p + rope_dim/2)` for NEOX. Dims at or past `rope_dim` pass through untouched in both.
///
/// `backward` is `ggml_rope_ext_back`: `ggml_compute_forward_rope_back` runs the SAME kernel with
/// `forward = false`, whose only effect is `sin_sign = -1` applied to the cached sine
/// (`ggml_rope_cache_init`) — `cos` untouched. See `Op::Rope::backward`.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn rope_ref(
    x: &[f32],
    positions: &[i32],
    rows: usize,
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    theta: f32,
    neox: bool,
    freq_factors: Option<&[f32]>,
    backward: bool,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let hf = rope_dim / 2;
    let sin_sign = if backward { -1.0f32 } else { 1.0 };
    for (r, &p0) in positions.iter().enumerate().take(rows) {
        for h in 0..n_head {
            let b = (r * n_head + h) * head_dim;
            for p in 0..hf {
                let (i0, i1) = if neox {
                    (p, p + hf)
                } else {
                    (2 * p, 2 * p + 1)
                };
                let mut ang = p0 as f32 * theta.powf(-2.0 * p as f32 / rope_dim as f32);
                if let Some(ff) = freq_factors {
                    ang /= ff[p];
                }
                let (s, c) = (ang.sin() * sin_sign, ang.cos());
                out[b + i0] = x[b + i0] * c - x[b + i1] * s;
                out[b + i1] = x[b + i0] * s + x[b + i1] * c;
            }
        }
    }
    out
}

/// `Op::Rope`'s two pairings, each against the from-definition reference above, on CPU and Vulkan.
///
/// `rope_dim < head_dim` so the pass-through tail is exercised, and `rope_dim/2` is odd so the NEOX
/// half-split does not coincide with any power-of-two lane boundary.
#[test]
fn rope_neox_and_norm_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, n_head, head_dim, rope_dim) = (3usize, 4usize, 24usize, 12usize);
    let theta = 10000.0f32;
    let xi = synth(rows * n_head * head_dim, 11);
    // CONSECUTIVE from a base: `rope.comp` derives each row's position as `pos_offset + row`,
    // which is what the seam always binds (one contiguous ubatch). A non-consecutive vector would
    // be testing something no caller can produce.
    let positions: Vec<i32> = (0..rows as i32).map(|i| i + 5).collect();

    let mut got = Vec::new();
    for neox in [false, true] {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * n_head * head_dim));
        let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
        let dst = g.output(f32d(rows * n_head * head_dim));
        g.push(Op::Rope {
            x,
            positions: pos,
            dst,
            rows: rows as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            rope_dim: rope_dim as u32,
            theta,
            freq_factors: None,
            x_stride: 0,
            neox,
            backward: false,
            x_off: 0,
            bias: None,
        });
        // `run` uploads f32 for every bound input; the positions tensor is I32, so bind by hand.
        let runner = |be: &dyn Backend| -> Vec<f32> {
            let plan = be.compile(&g).unwrap();
            let xb = be.alloc(xi.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(xb.as_ref(), bytemuck::cast_slice(&xi)).unwrap();
            let pb = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
            be.upload(pb.as_ref(), bytemuck::cast_slice(&positions))
                .unwrap();
            let ob = be.alloc(xi.len() * 4, BufferUsage::Readback).unwrap();
            let mut b = Bindings::new();
            b.bind(x, xb.as_ref());
            b.bind(pos, pb.as_ref());
            b.bind(dst, ob.as_ref());
            be.execute(plan.as_ref(), &b).unwrap();
            let mut bytes = vec![0u8; xi.len() * 4];
            be.download(ob.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
        };
        let want = rope_ref(
            &xi, &positions, rows, n_head, head_dim, rope_dim, theta, neox, None, false,
        );
        let c = runner(&cpu);
        let e = maxerr(&c, &want);
        println!("Rope(neox={neox}) cpu-vs-ref max_err={e:e}");
        assert!(e < 1e-5, "Rope(neox={neox}) diverges from reference: {e:e}");
        if let Some(vk) = gpu() {
            let v = runner(&vk);
            let e = maxerr(&v, &want);
            println!("Rope(neox={neox}) vulkan-vs-ref max_err={e:e}");
            assert!(e < 1e-4, "Rope(neox={neox}) diverges on Vulkan: {e:e}");
        }
        got.push(c);
    }

    // The two pairings must not be interchangeable — the failure mode this whole field exists for
    // is a port that picks the wrong one, which raises nothing and merely rotates other elements.
    // The pass-through tail is identical in both, so compare only the rotated slice.
    let mut worst = 0f32;
    for r in 0..rows {
        for h in 0..n_head {
            let b = (r * n_head + h) * head_dim;
            for i in 0..rope_dim {
                worst = nan_max(worst, (got[0][b + i] - got[1][b + i]).abs());
            }
            for i in rope_dim..head_dim {
                assert_eq!(
                    got[0][b + i],
                    got[1][b + i],
                    "the un-rotated tail must not depend on the pairing"
                );
            }
        }
    }
    println!("Rope NORM vs NEOX: max|Δ| over the rotated slice = {worst:e}");
    assert!(
        worst > 1e-2,
        "NORM and NEOX produced the same rotation — one of the two pairings is not being applied"
    );
}

// ── DeepSeek V4 attention primitives (docs/models/deepseek-v4.md § "Attention primitives") ──
//
// Four op-level capabilities, each with a reference written from the DEFINITION (llama.cpp's
// `deepseek4.cpp` / `ggml`), in f64, deliberately NOT transcribed from the interpreter arms under
// test. Nothing emits any of them yet.

/// Hand-written reference for `Op::QkNorm { weight: None }` — DeepSeek V4's Q norm, which is a bare
/// `ggml_rms_norm` over a `[head_dim, n_head, n_tokens]` reshape (`deepseek4.cpp`'s `build_attention`,
/// the `q_norm` callback). `ggml_rms_norm` normalizes over `ne[0]`, so the reduction is PER HEAD:
/// `out = x / sqrt(mean_head(x²) + eps)`, no weight anywhere. f64, from the definition.
fn head_rmsnorm_ref(x: &[f32], rows: usize, n_head: usize, head_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * n_head * head_dim];
    for hh in 0..rows * n_head {
        let b = hh * head_dim;
        let ss: f64 = (0..head_dim)
            .map(|i| (x[b + i] as f64).powi(2))
            .sum::<f64>()
            / head_dim as f64;
        let s = 1.0 / (ss + eps as f64).sqrt();
        for i in 0..head_dim {
            out[b + i] = (x[b + i] as f64 * s) as f32;
        }
    }
    out
}

/// The MISTAKE this test exists to catch: one reduction over the whole `n_head*head_dim` row
/// instead of one per head. Same formula, wrong `dim`.
fn row_rmsnorm_ref(x: &[f32], rows: usize, n_head: usize, head_dim: usize, eps: f32) -> Vec<f32> {
    head_rmsnorm_ref(x, rows, 1, n_head * head_dim, eps)
}

/// Rows whose per-head vectors have WILDLY different magnitudes (1e2 / 1e-2 / 1e0 / 3e1). A norm
/// taken across the whole row is dominated by head 0 and crushes heads 1-3 toward zero, so the two
/// references are far apart — which is what makes this input able to fail.
fn head_scale_rows(rows: usize, n_head: usize, head_dim: usize) -> Vec<f32> {
    let mag = [100.0f32, 0.01, 1.0, 30.0];
    (0..rows * n_head * head_dim)
        .map(|i| {
            let h = (i / head_dim) % n_head;
            let c = i % head_dim;
            mag[h % mag.len()] * ((((c * 7 + h * 3) % 13) as f32 - 6.0) * 0.15 + 1.0)
        })
        .collect()
}

/// `Op::QkNorm` with NO weight (V4's Q norm) normalizes PER HEAD, on CPU and on Vulkan.
///
/// The input's four heads span four orders of magnitude, so the whole-row reduction — the one
/// plausible wrong answer — is not merely different, it is off by orders of magnitude on three of
/// the four heads. That gap is asserted explicitly (`well-posed`), so the test cannot pass by
/// comparing two things that happen to agree.
#[test]
fn qknorm_weightless_normalizes_per_head() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, hd) = (2usize, 4usize, 16usize);
    let eps = 1e-6f32;
    let n = rows * nh * hd;

    let mut g = Graph::new();
    let x = g.input(f32d(n));
    let dst = g.output(f32d(n));
    g.push(Op::QkNorm {
        x,
        weight: None,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps,
        x_stride: 0,
    });

    let xi = head_scale_rows(rows, nh, hd);
    let ins = [(x, &xi[..])];
    let per_head = head_rmsnorm_ref(&xi, rows, nh, hd, eps);
    let per_row = row_rmsnorm_ref(&xi, rows, nh, hd, eps);
    let gap = maxerr(&per_head, &per_row);
    println!("QkNorm(weightless) per-head-vs-per-row reference gap={gap:e}");
    assert!(
        gap > 0.5,
        "input is not well posed: a whole-row norm would pass this test (gap={gap:e})"
    );

    let c = run(&cpu, &g, &ins, &[], dst, n);
    let e = maxerr(&c, &per_head);
    println!("QkNorm(weightless) cpu-vs-ref max_err={e:e}");
    assert!(e < 1e-5, "weightless QkNorm diverges on CPU: max_err={e:e}");

    if let Some(vk) = gpu() {
        let v = run(&vk, &g, &ins, &[], dst, n);
        let e = maxerr(&v, &per_head);
        println!("QkNorm(weightless) vulkan-vs-ref max_err={e:e}");
        assert!(
            e < 1e-5,
            "weightless QkNorm diverges on Vulkan: max_err={e:e}"
        );
    }
}

/// A weightless `Op::QkNorm` must equal a weighted one whose weight is all ones — the convention
/// `Op::RmsNorm`'s doc records, and the reason `weight: None` is a REPRESENTATION change and not a
/// numerics change. Pins that both arms compute the same thing on every backend.
#[test]
fn qknorm_weightless_matches_a_ones_weight() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, hd) = (2usize, 4usize, 16usize);
    let eps = 1e-6f32;
    let n = rows * nh * hd;
    let xi = head_scale_rows(rows, nh, hd);
    let ones = vec![1.0f32; hd];

    let build = |weighted: bool| {
        let mut g = Graph::new();
        let x = g.input(f32d(n));
        let w = g.weight(f32d(hd));
        let dst = g.output(f32d(n));
        g.push(Op::QkNorm {
            x,
            weight: weighted.then_some(w),
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            eps,
            x_stride: 0,
        });
        (g, x, w, dst)
    };
    let each = |be: &dyn Backend, name: &str| {
        let (gw, xw, ww, dw) = build(true);
        let with = run(be, &gw, &[(xw, &xi)], &[(ww, &ones)], dw, n);
        let (gn, xn, _, dn) = build(false);
        let without = run(be, &gn, &[(xn, &xi)], &[], dn, n);
        let e = maxerr(&with, &without);
        println!("QkNorm ones-weight vs weightless ({name}) max_err={e:e}");
        assert!(
            e == 0.0,
            "{name}: weightless QkNorm is not x*1.0 (err={e:e})"
        );
    };
    each(&cpu, "cpu");
    if let Some(vk) = gpu() {
        each(&vk, "vulkan");
    }
}

// ── Op::Rope { backward } (deepseek4's attention-output de-rope) ──────────────────────────────

/// De-roping is the exact inverse of roping: `Rope { backward: false }` then
/// `Rope { backward: true }` at the SAME position/theta/freq_factors returns the input.
///
/// That is the property, so it is what is asserted — and it is a property only because
/// `Op::Rope` carries no magnitude scale (see `Op::Rope::backward`: ggml's own `rope_back` is the
/// transpose, not the inverse, whenever YaRN's `mscale != 1`, and V4's `dsv4_rope_attn_factor`
/// is precisely the constant that makes `mscale == 1` at every one of its call sites).
///
/// The roundtrip alone would also pass if BOTH directions were no-ops, so the backward leg is
/// additionally compared against the f64 reference and asserted to differ from the forward leg.
/// Positions are non-trivial (37/38/39) and `rope_dim < head_dim`, so the pass-through tail is
/// exercised too.
#[test]
fn rope_back_inverts_rope_forward() {
    let cpu = infr_cpu::CpuBackend::new();
    let (rows, nh, hd, rope_dim) = (3usize, 2usize, 8usize, 4usize);
    let theta = 1e4f32;
    let n = rows * nh * hd;
    let xi = synth(n, 11);
    // Non-trivial positions: 37/38/39, not 0/1/2 (a de-rope at position 0 is the identity, so a
    // dropped sign would pass unnoticed there).
    let posv: Vec<i32> = vec![37, 38, 39];
    // YaRN per-pair divisors: V4's compressed layers rope (and de-rope) with a ramp, its ratio-0
    // layers plain. Both must invert, so both are run.
    let ffi: Vec<f32> = (0..rope_dim / 2).map(|p| 1.0 + p as f32 * 0.37).collect();

    for (name, use_ff) in [("plain", false), ("freq_factors", true)] {
        let rope = |backward: bool| {
            let mut g = Graph::new();
            let x = g.input(f32d(n));
            let p = g.input(TensorDesc::new(vec![rows], DType::I32));
            let ff = g.input(f32d(rope_dim / 2));
            let mid = g.internal(f32d(n));
            let dst = g.output(f32d(n));
            g.push(Op::Rope {
                x,
                positions: p,
                dst: if backward { mid } else { dst },
                rows: rows as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: use_ff.then_some(ff),
                x_stride: 0,
                neox: false,
                backward: false,
                x_off: 0,
                bias: None,
            });
            if backward {
                g.push(Op::Rope {
                    x: mid,
                    positions: p,
                    dst,
                    rows: rows as u32,
                    n_head: nh as u32,
                    head_dim: hd as u32,
                    rope_dim: rope_dim as u32,
                    theta,
                    freq_factors: use_ff.then_some(ff),
                    x_stride: 0,
                    neox: false,
                    backward: true,
                    x_off: 0,
                    bias: None,
                });
            }
            (g, x, p, ff, dst)
        };
        // A standalone backward rope, for the direct comparison against the reference.
        let back_only = || {
            let mut g = Graph::new();
            let x = g.input(f32d(n));
            let p = g.input(TensorDesc::new(vec![rows], DType::I32));
            let ff = g.input(f32d(rope_dim / 2));
            let dst = g.output(f32d(n));
            g.push(Op::Rope {
                x,
                positions: p,
                dst,
                rows: rows as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: rope_dim as u32,
                theta,
                freq_factors: use_ff.then_some(ff),
                x_stride: 0,
                neox: false,
                backward: true,
                x_off: 0,
                bias: None,
            });
            (g, x, p, ff, dst)
        };
        // `positions` is an I32 input; `run` uploads f32 words, so bind the bit-patterns.
        let posi: Vec<f32> = posv.iter().map(|&p| f32::from_bits(p as u32)).collect();
        let ff_used = use_ff.then_some(&ffi[..]);
        let fwd_ref = rope_ref(
            &xi, &posv, rows, nh, hd, rope_dim, theta, false, ff_used, false,
        );
        let back_ref = rope_ref(
            &xi, &posv, rows, nh, hd, rope_dim, theta, false, ff_used, true,
        );
        let sep = maxerr(&fwd_ref, &back_ref);
        println!("Rope({name}) forward-vs-backward reference separation={sep:e}");
        assert!(
            sep > 0.01,
            "{name}: input not well posed — forward and backward agree (sep={sep:e})"
        );

        let check = |be: &dyn Backend, bname: &str| {
            let (g, x, p, ff, dst) = back_only();
            let b = run(be, &g, &[(x, &xi), (p, &posi), (ff, &ffi)], &[], dst, n);
            let e = maxerr(&b, &back_ref);
            println!("Rope back({name},{bname}) vs ref max_err={e:e}");
            assert!(e < 1e-5, "{bname} {name}: backward rope wrong: {e:e}");
            let e = maxerr(&b, &fwd_ref);
            assert!(
                e > 0.01,
                "{bname} {name}: backward rope equals the forward one — the sign flip never landed"
            );

            let (g, x, p, ff, dst) = rope(true);
            let rt = run(be, &g, &[(x, &xi), (p, &posi), (ff, &ffi)], &[], dst, n);
            let e = maxerr(&rt, &xi);
            println!("Rope roundtrip({name},{bname}) vs input max_err={e:e}");
            assert!(
                e < 1e-5,
                "{bname} {name}: forward∘backward is not the identity: max_err={e:e}"
            );
        };
        check(&cpu, "cpu");
        if let Some(vk) = gpu() {
            check(&vk, "vulkan");
        }
    }
}

/// From-definition reference for `Op::ActQuant` (HF `transformers` `integrations/bitnet.py`).
fn act_quant_ref(x: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let amax = row.iter().fold(1e-5_f32, |m, &v| m.max(v.abs()));
        let scale = 127.0_f32 / amax;
        for c in 0..dim {
            out[r * dim + c] = (row[c] * scale).round_ties_even().clamp(-128.0, 127.0) / scale;
        }
    }
    out
}

/// `Op::ActQuant` (BitNet per-token 8-bit absmax rounding): CPU vs Vulkan across multi-row
/// (`act_quant`), single-row wide (`act_quant_wide`), `amax < 1e-5` clamp, exact `.5`
/// ties-to-even values, and in-place (`dst == x`).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn act_quant_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();

    // 1. Multi-row (300 cols, not a multiple of 256): exercises `amax < 1e-5` clamp (row 0),
    //    exact `.5` ties-to-even at scale=1.0 (row 1: amax=127.0), and general rows (2..5).
    let (rows, dim) = (5usize, 300usize);
    let mut xi = synth(rows * dim, 71);
    for (c, slot) in xi.iter_mut().enumerate().take(dim) {
        *slot = if c % 2 == 0 { 1e-7 } else { -2e-7 };
    }
    let ties = [
        127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 126.5, -126.5,
    ];
    for (c, &v) in ties.iter().enumerate() {
        xi[dim + c] = v;
    }
    let expected = act_quant_ref(&xi, rows, dim);
    // Sanity check ties-to-even on row 1 (scale == 1.0): 0.5->0, 1.5->2, 2.5->2, 3.5->4,
    // -0.5->0, -1.5->-2, -2.5->-2, -3.5->-4.
    assert_eq!(expected[dim + 1], 0.0);
    assert_eq!(expected[dim + 2], 2.0);
    assert_eq!(expected[dim + 3], 2.0);
    assert_eq!(expected[dim + 4], 4.0);
    assert_eq!(expected[dim + 5], 0.0);
    assert_eq!(expected[dim + 6], -2.0);
    assert_eq!(expected[dim + 7], -2.0);
    assert_eq!(expected[dim + 8], -4.0);

    let mut g = Graph::new();
    let x = g.input(f32d(rows * dim));
    let dst = g.output(f32d(rows * dim));
    g.push(Op::ActQuant {
        x,
        dst,
        rows: rows as u32,
        dim: dim as u32,
    });
    let c = run(&cpu, &g, &[(x, &xi)], &[], dst, rows * dim);
    let v = run(&vk, &g, &[(x, &xi)], &[], dst, rows * dim);
    assert_eq!(c, expected, "CPU ActQuant multi-row diverges from ref");
    assert_eq!(v, expected, "Vulkan ActQuant multi-row diverges from ref");

    // 2. Single-row wide (dim=2560, BitNet n_embd, exercises `act_quant_wide` 1024-thread vec4)
    //    and in-place (`dst == x`).
    let wide_dim = 2560usize;
    let mut xw = synth(wide_dim, 73);
    for (c, &val) in ties.iter().enumerate() {
        xw[c] = val;
    }
    let expected_w = act_quant_ref(&xw, 1, wide_dim);
    let mut gw = Graph::new();
    let x2 = gw.input(f32d(wide_dim));
    let dst2 = gw.output(f32d(wide_dim));
    gw.push(Op::Copy {
        src: x2,
        src_off: 0,
        dst: dst2,
        dst_off: 0,
        n: wide_dim as u32,
    });
    gw.push(Op::ActQuant {
        x: dst2,
        dst: dst2,
        rows: 1,
        dim: wide_dim as u32,
    });
    let cw = run(&cpu, &gw, &[(x2, &xw)], &[], dst2, wide_dim);
    let vw = run(&vk, &gw, &[(x2, &xw)], &[], dst2, wide_dim);
    assert_eq!(cw, expected_w, "CPU ActQuant wide in-place diverges");
    assert_eq!(vw, expected_w, "Vulkan ActQuant wide in-place diverges");
}
