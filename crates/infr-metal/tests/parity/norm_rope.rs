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

fn check_rmsnorm_parity_kern(rows: usize, dim: usize, seed: u64, expect_kern: &str) {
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
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, rows * dim);
    let names = be.dispatched_kernel_names();
    assert!(
        names.contains(&expect_kern),
        "rows={rows} dim={dim}: expected Metal kernel `{expect_kern}` to dispatch; saw {names:?}"
    );
    let cpu = CpuBackend::new();
    let reference = run(&cpu, &g, &bound, dst, rows * dim);
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(
            mm.is_finite() && err <= 1e-5,
            "rows={rows} dim={dim} elem {i}: ref={r} metal={mm} err={err} > 1e-5"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn rmsnorm_wide_and_vec4_up_to_32_rows_parity() {
    check_rmsnorm_parity_kern(8, 2048, 107, "rmsnorm_vec4_f32");
    check_rmsnorm_parity_kern(32, 2048, 109, "rmsnorm_vec4_f32");
    check_rmsnorm_parity_kern(33, 2048, 110, "rmsnorm_f32");
    check_rmsnorm_parity_kern(8, 1152, 111, "rmsnorm_wide_f32");
    check_rmsnorm_parity_kern(32, 1152, 113, "rmsnorm_wide_f32");
    check_rmsnorm_parity_kern(33, 1152, 114, "rmsnorm_f32");
    check_rmsnorm_parity_kern(8, 512, 115, "rmsnorm_f32");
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

/// Metal counterpart of Vulkan's `ops::tests::rope_angle_matches_f64`: drives `common.metal`'s
/// `rope_sincos` and `exact_div` directly through a tiny test kernel appended to
/// `infr_metal::msl_source()` (compiled with `infr_metal::compile_options()`). Holds `exact_div`
/// bit-for-bit to binary32 `/` (including subnormals, zeros, infinities, and NaN) and
/// `rope_sincos` to `<= 2 ulp` for `|x| < pi/4` and `<= 2^-22` absolute up to `ROPE_ANGLE_MAX`,
/// returning `NaN` past `ROPE_ANGLE_MAX`.
#[test]
#[ignore = "requires a Metal GPU"]
fn rope_angle_matches_f64() {
    const ROPE_SINCOS_ABS: f64 = 1.0 / 4_194_304.0;
    const TEST_KERNEL: &str = r#"
struct RopeAngleTestParams { uint n; uint mode; };
kernel void rope_angle_test(device const float* x [[buffer(0)]],
                            device float*       y [[buffer(1)]],
                            constant RopeAngleTestParams& p [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    if (p.mode == 0u) {
        float2 sc = rope_sincos(x[i]);
        y[2u * i] = sc.x;
        y[2u * i + 1u] = sc.y;
    } else {
        y[i] = exact_div(x[2u * i], x[2u * i + 1u]);
    }
}
"#;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
        MTLLibrary, MTLResourceOptions, MTLSize,
    };
    use std::ptr::NonNull;

    let dev = MTLCreateSystemDefaultDevice().expect("no Metal device");
    let queue = dev.newCommandQueue().expect("command queue");
    let mut src = infr_metal::msl_source();
    src.push_str(TEST_KERNEL);
    let lib = dev
        .newLibraryWithSource_options_error(
            &NSString::from_str(&src),
            Some(&infr_metal::compile_options()),
        )
        .expect("compile MSL with rope_angle_test");
    let func = lib
        .newFunctionWithName(&NSString::from_str("rope_angle_test"))
        .expect("get rope_angle_test");
    let pso = dev
        .newComputePipelineStateWithFunction_error(&func)
        .expect("rope_angle_test pipeline");

    let run_test = |mode: u32, n: usize, x: &[f32]| -> Vec<f32> {
        let out_len = if mode == 0 { 2 * n } else { n };
        let xb_ptr = NonNull::new(x.as_ptr().cast_mut().cast()).expect("slice pointer is non-null");
        // SAFETY: `x` is valid for `size_of_val(x)` bytes; Metal copies into the new buffer.
        let xb = unsafe {
            dev.newBufferWithBytes_length_options(
                xb_ptr,
                std::mem::size_of_val(x),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .expect("allocate xb");
        let yb = dev
            .newBufferWithLength_options(out_len * 4, MTLResourceOptions::StorageModeShared)
            .expect("allocate yb");
        let mut params = [0u8; 8];
        params[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        params[4..8].copy_from_slice(&mode.to_ne_bytes());
        let cb = queue.commandBuffer().expect("command buffer");
        let enc = cb.computeCommandEncoder().expect("compute encoder");
        enc.setComputePipelineState(&pso);
        let params_ptr =
            NonNull::new(params.as_ptr().cast_mut().cast()).expect("array pointer is non-null");
        // SAFETY: `xb`/`yb` stay alive for the command buffer's lifetime at offset 0 and `params`
        // is valid for `params.len()` bytes (copied inline by Metal).
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*xb), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*yb), 0, 1);
            enc.setBytes_length_atIndex(params_ptr, params.len(), 2);
        }
        let tgw = 64usize.min(pso.maxTotalThreadsPerThreadgroup());
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: n,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tgw,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(
            cb.status(),
            MTLCommandBufferStatus::Completed,
            "rope_angle_test command buffer failed"
        );
        // SAFETY: `yb` is shared-storage, `out_len` f32s long, and GPU work has completed.
        let slice =
            unsafe { std::slice::from_raw_parts(yb.contents().as_ptr() as *const f32, out_len) };
        slice.to_vec()
    };

    // 1. `exact_div` bit-for-bit against binary32 `/`.
    let mut pairs: Vec<f32> = Vec::new();
    for pos in (0..131_072u32).step_by(509) {
        for (i, f) in infr_core::math::rope_freqs(5e5, 64).iter().enumerate() {
            pairs.extend([pos as f32 * f, 1.0 + i as f32 * 0.25]);
            pairs.extend([pos as f32 * f, 1e30]);
        }
    }
    let mut rng = rngr::XorShift32::new(0x2545_f491);
    for _ in 0..1 << 16 {
        let mut next = || {
            let seed = rng.next_u32();
            f32::from_bits((seed & 0x007f_ffff) | ((107 + (seed >> 23) % 41) << 23))
        };
        pairs.extend([next(), next()]);
    }
    let got = run_test(1, pairs.len() / 2, &pairs);
    let bad: Vec<_> = pairs
        .chunks(2)
        .zip(&got)
        .filter(|(ab, g)| (ab[0] / ab[1]).to_bits() != g.to_bits())
        .take(8)
        .map(|(ab, g)| (ab[0], ab[1], *g))
        .collect();
    assert!(
        bad.is_empty(),
        "exact_div differs from the CPU a / b: {bad:?}"
    );
    let special = [
        0.0f32,
        -0.0,
        1e-40,
        -3e-41,
        1.0,
        3.0,
        1e38,
        3.4e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let sp: Vec<f32> = special
        .iter()
        .flat_map(|&a| special.iter().flat_map(move |&b| [a, b]))
        .collect();
    let got_sp = run_test(1, sp.len() / 2, &sp);
    for (ab, g) in sp.chunks(2).zip(&got_sp) {
        let want = ab[0] / ab[1];
        assert!(
            want.to_bits() == g.to_bits() || (want.is_nan() && g.is_nan()),
            "exact_div({}, {}) = {g}, the CPU's {want}",
            ab[0],
            ab[1]
        );
    }

    // 2. `rope_sincos` over the RoPE domain up to `ROPE_ANGLE_MAX`.
    let mut xs: Vec<f32> = (0..1 << 20)
        .map(|i| i as f32 * (1.25 * 131_072.0 / (1 << 20) as f32))
        .collect();
    for &theta in &[1e4f32, 5e5, 1e6] {
        let freqs = infr_core::math::rope_freqs(theta, 128);
        for pos in (0..131_072u32).step_by(61) {
            xs.extend(freqs.iter().step_by(7).map(|f| pos as f32 * f));
        }
    }
    let mut rng = rngr::XorShift32::new(0x9e37_79b9);
    let mut next = move || rng.next_u32();
    let limit = infr_core::math::ROPE_ANGLE_MAX;
    xs.extend((0..1 << 18).map(|_| 131_072.0 + (next() >> 8) as f32 * (limit - 131_072.0) / limit));
    let odd_max = (limit as f64 / std::f64::consts::FRAC_PI_4) as u32 / 2;
    for _ in 0..1 << 16 {
        let j = 2 * (next() % odd_max) + 1;
        let c = (j as f64 * std::f64::consts::FRAC_PI_4) as f32;
        for d in -3i32..=3 {
            let v = f32::from_bits(c.to_bits().wrapping_add_signed(d));
            if v <= limit {
                xs.push(v);
            }
        }
    }
    xs.push(limit);
    xs.extend((0..126).map(|e| 2f32.powi(-e)));
    xs.extend([1e-30f32, 3e-8]);
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
    for c in [FRAC_PI_4, FRAC_PI_2, PI, 3.0 * FRAC_PI_2, TAU] {
        xs.extend([
            c,
            f32::from_bits(c.to_bits() - 1),
            f32::from_bits(c.to_bits() + 1),
        ]);
    }
    let neg: Vec<f32> = xs.iter().map(|x| -x).collect();
    xs.extend(neg);
    let got = run_test(0, xs.len(), &xs);
    let ulp = |v: f64| {
        let v = v.abs().max(f32::MIN_POSITIVE as f64);
        2f64.powi(v.log2().floor() as i32 - 23)
    };
    let mut bad = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        let xd = x as f64;
        for (g, w) in [(got[2 * i], xd.sin()), (got[2 * i + 1], xd.cos())] {
            let err = (g as f64 - w).abs();
            let ok = if xd.abs() < std::f64::consts::FRAC_PI_4 {
                err <= 2.0 * ulp(w)
            } else {
                err <= ROPE_SINCOS_ABS
            };
            if !ok && bad.len() < 8 {
                bad.push((x, g, w));
            }
        }
    }
    assert!(bad.is_empty(), "rope_sincos misses its bound: {bad:?}");
    let past = [f32::from_bits(limit.to_bits() + 1), 3e7, 1e10, -1e10];
    let got = run_test(0, past.len(), &past);
    assert!(
        got.iter().all(|v| v.is_nan()),
        "rope_sincos past 2^24 must be NaN: {past:?} -> {got:?}"
    );
}

/// End-to-end high-position RoPE accuracy across `Op::Rope` (NORM/NEOX) and `Op::QkNormRope`
/// (with `freq_factors`): host `rope_freqs` + `exact_div` + `rope_sincos` stay within 1e-5 of
/// the CPU reference even at million-token positions.
#[test]
#[ignore = "requires a Metal GPU"]
fn rope_high_position_accuracy_parity() {
    let positions: Vec<i32> = vec![100_003, 1_048_573, 8_388_607];
    let (rows, nh, hd, rd) = (positions.len(), 4usize, 128usize, 64usize);
    let n = rows * nh * hd;
    let ffv: Vec<f32> = (0..rd / 2)
        .map(|i| {
            if i == rd / 2 - 1 {
                1e30
            } else {
                1.0 + i as f32 * 0.25
            }
        })
        .collect();
    for neox in [false, true] {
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
            theta: 500_000.0,
            freq_factors: Some(ff),
            x_stride: 0,
            neox,
            backward: false,
            x_off: 0,
            bias: None,
        });
        let bound = vec![
            (x, f32_bytes(&rand_f32(n, 4301 + u64::from(neox)))),
            (pos, i32_bytes(&positions)),
            (ff, f32_bytes(&ffv)),
        ];
        assert_parity(&g, &bound, dst, n, 1e-5);
    }
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    let w = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
    let ff = g.input(TensorDesc::new(vec![rd / 2], DType::F32));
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
        theta: 1_000_000.0,
        eps: 1e-6,
        freq_factors: Some(ff),
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(n, 4303))),
        (w, f32_bytes(&rand_f32(hd, 4304))),
        (pos, i32_bytes(&positions)),
        (ff, f32_bytes(&ffv)),
    ];
    assert_parity(&g, &bound, dst, n, 1e-5);
}
