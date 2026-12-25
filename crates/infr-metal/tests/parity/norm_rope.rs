//! The norms and RoPE.

use super::*;

#[test]
#[ignore = "requires a Metal GPU"]
fn act_quant_parity() {
    // Multi-row (300 cols): `amax < 1e-5` clamp on row 0, exact `.5` ties-to-even at scale=1.0
    // on row 1, and general rows 2..5.
    let (rows, dim) = (5usize, 300usize);
    let mut xi = rand_f32(rows * dim, 71);
    for (c, slot) in xi.iter_mut().enumerate().take(dim) {
        *slot = if c % 2 == 0 { 1e-7 } else { -2e-7 };
    }
    let ties = [
        127.0, 0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 126.5, -126.5,
    ];
    for (c, &v) in ties.iter().enumerate() {
        xi[dim + c] = v;
    }
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::ActQuant {
        x,
        dst,
        rows: rows as u32,
        dim: dim as u32,
    });
    assert_parity(&g, &[(x, f32_bytes(&xi))], dst, rows * dim, 1e-5);

    // Single-row wide (2560 cols, exercises `act_quant_wide_f32`) in place (`dst == x`).
    let wide_dim = 2560usize;
    let mut xw = rand_f32(wide_dim, 73);
    for (c, &v) in ties.iter().enumerate() {
        xw[c] = v;
    }
    let mut gw = Graph::new();
    let x2 = gw.input(TensorDesc::new(vec![1, wide_dim], DType::F32));
    gw.push(Op::ActQuant {
        x: x2,
        dst: x2,
        rows: 1,
        dim: wide_dim as u32,
    });
    let bound = vec![(x2, f32_bytes(&xw))];
    let cpu = run_multi(&CpuBackend::new(), &gw, &bound, &[(x2, wide_dim)]).remove(0);
    let metal = run_multi(
        &MetalBackend::new().expect("metal backend"),
        &gw,
        &bound,
        &[(x2, wide_dim)],
    )
    .remove(0);
    assert_close(&cpu, &metal, 1e-5, "in-place wide act_quant");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_parity() {
    let (rows, dim) = (7usize, 512usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * dim, 10))),
        (w, f32_bytes(&rand_f32(dim, 11))),
    ];
    assert_parity(&g, &bound, dst, rows * dim, 1e-5);
}

fn check_rmsnorm_parity(rows: usize, dim: usize, seed: u64) {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * dim, seed))),
        (w, f32_bytes(&rand_f32(dim, seed + 1))),
    ];
    assert_parity(&g, &bound, dst, rows * dim, 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_vec4_decode_shape_parity() {
    check_rmsnorm_parity(1, 5376, 101);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_vec4_multirow_gate_parity() {
    check_rmsnorm_parity(4, 2048, 103);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_scalar_fallback_shape_parity() {
    check_rmsnorm_parity(1, 2049, 105);
}

/// Input rows for the LayerNorm parity check, chosen so the two things that make a mean-centred
/// norm different are OBSERVABLE (the same battery as `infr-llama`'s
/// `seam_op_parity/norm_rope.rs`):
///
/// * row 0 — mean ≈ 20 with a spread of ≈ ±2, so an RMS norm (which never subtracts the mean)
///   divides by ≈ 20 where LayerNorm divides by ≈ 1.2. Already-zero-mean rows would pass against
///   `Op::RmsNorm` and prove nothing.
/// * row 1 — `0.5 ± 1/1024`, i.e. `var ≈ 9.54e-7` against `eps = 1e-6`: same order, so eps inside
///   the sqrt (scale ≈ 715) and eps outside it (≈ 1023) disagree by 43% on this row alone.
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

/// `Op::LayerNorm` (deepseek32's `indexer_k_norm`) vs the CPU reference interpreter. `dim = 300`
/// is not a multiple of the 32-lane simdgroup the kernel strides with, so the reduction's tail
/// iteration is exercised.
#[test]
#[ignore = "requires a Metal GPU"]
fn layernorm_parity() {
    let (rows, dim) = (7usize, 300usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let b = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::LayerNorm {
        x,
        weight: w,
        bias: b,
        dst,
        rows: rows as u32,
        dim: dim as u32,
        eps: 1e-6, // deepseek32's hardcoded f_norm_eps
    });
    let bound = vec![
        (x, f32_bytes(&layernorm_rows(rows, dim))),
        (w, f32_bytes(&rand_f32(dim, 131))),
        (b, f32_bytes(&rand_f32(dim, 132))),
    ];
    assert_parity(&g, &bound, dst, rows * dim, 1e-4);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn qknorm_parity() {
    let (rows, nh, hd) = (5usize, 8usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::QkNorm {
        x,
        weight: Some(w),
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps: 1e-6,
        x_stride: 0,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 12))),
        (w, f32_bytes(&rand_f32(hd, 13))),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_add_parity() {
    // dst is read-modify-written: non-zero residual, a row width off the 32-lane grid (300), a
    // decode row, and an in-place dst == x case.
    for (rows, dim, in_place, scale) in [
        (5usize, 300usize, false, 1.0f32),
        (1, 512, false, 0.5),
        (4, 128, true, 0.5),
    ] {
        let n = rows * dim;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
        let w = g.weight(TensorDesc::new(vec![dim], DType::F32));
        let dst = if in_place {
            x
        } else {
            g.input(TensorDesc::new(vec![rows, dim], DType::F32))
        };
        g.push(Op::RmsNormAdd {
            x,
            weight: w,
            dst,
            rows: rows as u32,
            dim: dim as u32,
            eps: 1e-6,
            scale,
        });
        let mut bound = vec![
            (x, f32_bytes(&rand_f32(n, 220 + rows as u64))),
            (w, f32_bytes(&rand_f32(dim, 221))),
        ];
        if !in_place {
            bound.push((dst, f32_bytes(&rand_f32(n, 222))));
        }
        let reads = [(dst, n)];
        let cpu = run_multi(&CpuBackend::new(), &g, &bound, &reads);
        let metal = run_multi(
            &MetalBackend::new().expect("metal backend"),
            &g,
            &bound,
            &reads,
        );
        assert_close(
            &cpu[0],
            &metal[0],
            1e-5,
            &format!("rmsnorm_add rows={rows} dim={dim} in_place={in_place} scale={scale}"),
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gated_rmsnorm_in_place_parity() {
    let (rows, nh, hd) = (3usize, 16usize, 128usize);
    let n = rows * nh * hd;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let gate = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::GatedRmsNorm {
        x,
        weight: w,
        gate,
        dst: x,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps: 1e-6,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(n, 107))),
        (w, f32_bytes(&rand_f32(hd, 108))),
        (gate, f32_bytes(&rand_f32(n, 109))),
    ];
    let cpu = run_multi(&CpuBackend::new(), &g, &bound, &[(x, n)]).remove(0);
    let metal_be = MetalBackend::new().expect("metal backend");
    assert!(metal_be.capabilities().gated_rmsnorm);
    let metal = run_multi(&metal_be, &g, &bound, &[(x, n)]).remove(0);
    assert_close(&cpu, &metal, 1e-5, "in-place gated rmsnorm");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rope_parity() {
    let (rows, nh, hd, rd) = (4usize, 6usize, 128usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Rope {
        x,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 10000.0,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    });
    let positions: Vec<i32> = (0..rows as i32).map(|i| i + 3).collect();
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 30))),
        (pos, i32_bytes(&positions)),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rope_partial_with_freq_factors_parity() {
    // rope_dim < head_dim (dims beyond rope_dim pass through) + per-pair freq_factors divisor
    let (rows, nh, hd, rd) = (3usize, 4usize, 128usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let ff = g.input(TensorDesc::new(vec![rd / 2], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Rope {
        x,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 1000000.0,
        freq_factors: Some(ff),
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    });
    let positions: Vec<i32> = (0..rows as i32).map(|i| i * 2 + 1).collect();
    let ffv: Vec<f32> = (0..rd / 2).map(|i| 1.0 + i as f32 * 0.1).collect();
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 31))),
        (pos, i32_bytes(&positions)),
        (ff, f32_bytes(&ffv)),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn qknormrope_parity() {
    let (rows, nh, hd, rd) = (4usize, 8usize, 128usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 10000.0,
        eps: 1e-6,
        x_stride: 0,
        freq_factors: None,
        x_off: 0,
        x_head_stride: 0,
    });
    let positions: Vec<i32> = (0..rows as i32).map(|i| i + 1).collect();
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 32))),
        (w, f32_bytes(&rand_f32(hd, 33))),
        (pos, i32_bytes(&positions)),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// The qwen35 MTP head's exact QkNormRope shape: head_dim=256 with a PARTIAL rope_dim=64 (dims
// 64..256 pass through unrotated) and a high freq_base (1e7). The `qknormrope_parity` above only
// exercises head_dim==rope_dim==128 at theta 1e4, so partial rope at hd=256 was uncovered — the
// one caller is the MTP head, whose per-draft decode diverged from CPU starting at position 2
// (position 0's rotation is identity, so a rotation bug only shows once the angle is non-trivial).
// rows here span positions 0..6 explicitly so the ≥2 positions are on the tested path.
#[test]
#[ignore = "requires a Metal GPU"]
fn qknormrope_hd256_partial_parity() {
    let (rows, nh, hd, rd) = (6usize, 16usize, 256usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 1.0e7,
        eps: 1e-6,
        x_stride: 0,
        freq_factors: None,
        x_off: 0,
        x_head_stride: 0,
    });
    let positions: Vec<i32> = (0..rows as i32).collect(); // 0,1,2,3,4,5 — includes pos >= 2
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * nh * hd, 34))),
        (w, f32_bytes(&rand_f32(hd, 35))),
        (pos, i32_bytes(&positions)),
    ];
    assert_parity(&g, &bound, dst, rows * nh * hd, 1e-4);
}

// ── DeepSeek V4 attention primitives (docs/models/deepseek-v4.md § "Attention primitives") ──
//
// Metal-vs-CPU for the three ops V4's attention extended. The op-level references live with
// the Vulkan probes (`norm_rope.rs` and `attention.rs` in `infr-llama/tests/seam_op_parity/`); here
// the CPU interpreter — which those references already validated — is the oracle, exactly as every
// other test in this suite.
// NOTE: these tests have never run on Apple hardware in this session (no Apple hardware
// available); the macOS CI job is the first real execution of these three.

/// `Op::QkNorm { weight: None }` — deepseek4's weightless per-head Q norm. Heads with wildly
/// different magnitudes, so a whole-row reduction (the mistake) cannot pass.
#[test]
#[ignore = "requires a Metal GPU"]
fn qknorm_weightless_parity() {
    let (rows, nh, hd) = (5usize, 8usize, 128usize);
    let n = rows * nh * hd;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::QkNorm {
        x,
        weight: None,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps: 1e-6,
        x_stride: 0,
    });
    // Per-head magnitudes spanning 1e-2 .. 1e2: a row-wide norm would crush all but the largest.
    let base = rand_f32(n, 4242);
    let xi: Vec<f32> = base
        .iter()
        .enumerate()
        .map(|(i, &v)| v * [100.0f32, 0.01, 1.0, 30.0][((i / hd) % nh) % 4])
        .collect();
    let bound = vec![(x, f32_bytes(&xi))];
    assert_parity(&g, &bound, dst, n, 1e-5);
}

/// `Op::Rope { backward: true }` — deepseek4's attention-output de-rope. Both legs are asserted:
/// the backward rope against the CPU interpreter, and forward∘backward against the input (the
/// property `Op::Rope::backward` claims). `rope_dim < head_dim` and non-trivial positions.
#[test]
#[ignore = "requires a Metal GPU"]
fn rope_backward_parity() {
    let (rows, nh, hd, rd) = (3usize, 4usize, 128usize, 64usize);
    let n = rows * nh * hd;
    let positions: Vec<i32> = vec![37, 38, 39];
    let xi = rand_f32(n, 4243);
    let ffv: Vec<f32> = (0..rd / 2).map(|i| 1.0 + i as f32 * 0.1).collect();

    // Leg 1: a standalone backward rope, Metal vs CPU.
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let ff = g.input(TensorDesc::new(vec![rd / 2], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Rope {
        x,
        positions: pos,
        dst,
        rows: rows as u32,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta: 10000.0,
        freq_factors: Some(ff),
        x_stride: 0,
        neox: false,
        backward: true,
        x_off: 0,
        bias: None,
    });
    let bound = vec![
        (x, f32_bytes(&xi)),
        (pos, i32_bytes(&positions)),
        (ff, f32_bytes(&ffv)),
    ];
    assert_parity(&g, &bound, dst, n, 1e-4);

    // Leg 2: forward then backward must return the input, on the device.
    let mut g2 = Graph::new();
    let x2 = g2.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let pos2 = g2.input(TensorDesc::new(vec![rows], DType::I32));
    let ff2 = g2.input(TensorDesc::new(vec![rd / 2], DType::F32));
    let mid = g2.internal(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let dst2 = g2.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    for (src, out, backward) in [(x2, mid, false), (mid, dst2, true)] {
        g2.push(Op::Rope {
            x: src,
            positions: pos2,
            dst: out,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: rd as u32,
            theta: 10000.0,
            freq_factors: Some(ff2),
            x_stride: 0,
            neox: false,
            backward,
            x_off: 0,
            bias: None,
        });
    }
    let bound2 = vec![
        (x2, f32_bytes(&xi)),
        (pos2, i32_bytes(&positions)),
        (ff2, f32_bytes(&ffv)),
    ];
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        &g2,
        &bound2,
        dst2,
        n,
    );
    assert_close(
        &xi,
        &mtl,
        1e-4,
        "metal rope forward∘backward is not the identity",
    );
}
