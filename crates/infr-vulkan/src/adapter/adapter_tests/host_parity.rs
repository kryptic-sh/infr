//! Graphs run through the adapter and compared with a host reference.

use super::quant_blocks::{deq_q8, q8_0};
use super::*;
use std::sync::Arc;

/// Prove the adapter machinery end-to-end (compile → bind → execute → download): a one-op
/// `RmsNorm` graph run through the Vulkan seam must match a host reference. (Milestone #2: a
/// small graph runs on Vulkan.)
///
/// On the SHARED harness (`infr_testkit::run_graph`) — see the `linear_graph_matches_host`
/// doc for what the conversion buys and what is left to follow up.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn rmsnorm_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim, eps) = (2usize, 8usize, 1e-6f32);
    let x: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.1 - 0.4).collect();
    let w: Vec<f32> = (0..dim).map(|i| 1.0 + i as f32 * 0.05).collect();
    // host reference rmsnorm
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        let b = r * dim;
        let ss = (0..dim).map(|i| x[b + i] * x[b + i]).sum::<f32>() / dim as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..dim {
            want[b + i] = x[b + i] * s * w[i];
        }
    }
    // build the graph
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::RmsNorm {
        x: xi,
        weight: wi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        eps,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, infr_testkit::f32_bytes(&w)),
        ],
        yi,
        rows * dim,
    );
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "rmsnorm mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// `Op::AttnTemp` against an f64 reference of `llm_graph_input_attn_temp`'s factor, out of
/// place and in place, on every shared case. The device logarithm is the GLSL `log`, a few f32
/// ulps from the reference's f64 one, hence the looser bound than the CPU's.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attn_temp_matches_the_reference_factor() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    for case in infr_testkit::attn_temp_cases() {
        infr_testkit::check_attn_temp(&be_, case, f64::ln, 4e-6);
    }
}

/// A one-op `GatedRmsNorm` graph (fused per-head RMSNorm + SiLU gate, qwen35 DeltaNet z-gate)
/// through the seam must match `rmsnorm(x,w) * silu(z)` computed in two host passes — i.e.
/// the SAME thing the split `QkNorm`→`GatedAct` pair produces. Multi-head (n_head=2) shape so
/// the per-head reduction boundary is exercised, not just a single-row rmsnorm.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_rmsnorm_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, n_head, head_dim, eps) = (2usize, 2usize, 8usize, 1e-6f32);
    let dim = n_head * head_dim;
    let x: Vec<f32> = (0..rows * dim).map(|i| i as f32 * 0.1 - 0.4).collect();
    let w: Vec<f32> = (0..head_dim).map(|i| 1.0 + i as f32 * 0.05).collect();
    let z: Vec<f32> = (0..rows * dim).map(|i| (i as f32 * 0.37).sin()).collect();
    let silu = |v: f32| v / (1.0 + (-v).exp());
    // host reference: per-head rmsnorm, then elementwise silu(z) gate — the split-op semantics.
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        for h in 0..n_head {
            let b = (r * n_head + h) * head_dim;
            let ss = (0..head_dim).map(|i| x[b + i] * x[b + i]).sum::<f32>() / head_dim as f32;
            let s = 1.0 / (ss + eps).sqrt();
            for i in 0..head_dim {
                want[b + i] = x[b + i] * s * w[i] * silu(z[b + i]);
            }
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![head_dim], DType::F32));
    let zi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::GatedRmsNorm {
        x: xi,
        weight: wi,
        gate: zi,
        dst: yi,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        eps,
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let wb = be_.alloc(head_dim * 4, BufferUsage::Weights).unwrap();
    let zb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be_.upload(wb.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be_.upload(zb.as_ref(), bytemuck::cast_slice(&z)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(zi, zb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * dim];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "gated_rmsnorm mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Linear` graph (f16 weight, 1-row GEMV) through the seam must match a host matvec.
///
/// **On the shared harness** (backend-unification candidate H): the graph build stays here —
/// it IS what the test is about — but the bind/alloc/upload/compile/execute/download ladder and
/// the host oracle now come from `infr-testkit`, which cpu/metal drive the same way. Same
/// shapes, same reference, same tolerance; ~20 lines of boilerplate gone.
///
/// Follow-up: the other ~70 `*_matches_host` tests in this crate can move the same way, but
/// several (the `moe_ffn_*` family, the pager/mmq integration tests) build multi-op graphs with
/// several read-back tensors, which needs a multi-output `run_graph` the harness does not have
/// yet. Converted here + `rmsnorm_graph_matches_host` + `gated_act_silu_matches_host` to prove
/// the shape, deliberately NOT mass-rewritten.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn linear_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (in_f, out_f) = (16usize, 4usize);
    let x: Vec<f32> = (0..in_f).map(|i| i as f32 * 0.1 - 0.8).collect();
    let w: Vec<f32> = (0..out_f * in_f).map(|i| (i as f32 * 0.03).sin()).collect();
    let wf16 = infr_testkit::f16_bytes(&w);
    // Host reference uses the same f16-rounded weight the GPU reads — i.e. the shared decode
    // oracle over the SAME bytes, then the shared reference GEMV.
    let wq = infr_testkit::dequant_oracle(DType::F16, &wf16);
    let want = infr_testkit::ref_linear(&x, &wq, 1, in_f, out_f);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
    let yi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[(xi, infr_testkit::f32_bytes(&x)), (wi, wf16)],
        yi,
        out_f,
    );
    for o in 0..out_f {
        assert!(
            (got[o] - want[o]).abs() < 1e-2,
            "linear mismatch at {o}: got {} want {}",
            got[o],
            want[o]
        );
    }
}

/// Prefill GEMMs whose `in_f` is a multiple of 32 but not of 64 must match a host reference.
/// The narrow warptiles stage k in 64-wide steps with no tail guard, so on such a width the
/// last step folds the next row's first 32 elements into every dot. Each shape reaches one of
/// the routes that picked such a tile: the A_GLOBAL tile (Q8_0), split-K (`in_f >= 1024`,
/// Q8_0 and the F16 arm), and `matmul_native_off`'s narrow pick (Q5_0, BF16 — no A_GLOBAL
/// build).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn linear_gemm_k_odd_32_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !crate::test_has_f16_coopmat(&be_, "linear_gemm_k_odd_32_matches_host") {
        return;
    }
    let (m, out_f) = (64usize, 128usize);
    let mut bad = Vec::new();
    for (dt, in_f) in [
        (DType::Q8_0, 480usize),
        (DType::Q8_0, 1056),
        (DType::Q5_0, 480),
        (DType::Bf16, 480),
        (DType::F16, 1056),
    ] {
        let (blk_elems, blk_bytes) = infr_gguf::block_layout(dt);
        // 0x00..=0x3F keeps every f16/bf16 scale or value finite and small.
        let wb: Vec<u8> = (0..out_f * in_f / blk_elems * blk_bytes)
            .map(|i| ((i.wrapping_mul(2654435761) >> 7) % 0x40) as u8)
            .collect();
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
            .collect();
        let want =
            infr_testkit::ref_linear(&x, &infr_testkit::dequant_oracle(dt, &wb), m, in_f, out_f);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
        let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: yi,
            m: m as u32,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let got = infr_testkit::run_graph(
            &be_,
            &g,
            &[(xi, infr_testkit::f32_bytes(&x)), (wi, wb)],
            yi,
            m * out_f,
        );
        // Worst deviation against the reference RMS: f16 operands land near 1e-3, a folded
        // 32-element tail near 1.
        let rms =
            (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let worst = got.iter().zip(&want).fold(0f64, |a, (g, w)| {
            infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
        });
        let off = worst / rms;
        println!("{dt:?} m={m} in_f={in_f} out_f={out_f}: {off:.2e} of the output RMS");
        if off.is_nan() || off >= 1e-2 {
            bad.push(format!("{dt:?} in_f={in_f}"));
        }
    }
    assert!(
        bad.is_empty(),
        "GEMMs diverge from the host reference: {bad:?}"
    );
}

/// A one-op `GatedAct` (SwiGLU: silu(gate)·up) graph through the seam must match a host loop.
///
/// On the SHARED harness (`infr_testkit::run_graph`) — see `linear_graph_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn gated_act_silu_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let nff = 8usize;
    let gate: Vec<f32> = (0..nff).map(|i| i as f32 * 0.2 - 0.7).collect();
    let up: Vec<f32> = (0..nff).map(|i| 1.0 - i as f32 * 0.1).collect();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let want: Vec<f32> = (0..nff).map(|i| silu(gate[i]) * up[i]).collect();
    let mut g = Graph::new();
    let gi = g.input(TensorDesc::new(vec![1, nff], DType::F32));
    let ui = g.input(TensorDesc::new(vec![1, nff], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, nff], DType::F32));
    g.push(Op::GatedAct {
        gate: gi,
        up: ui,
        dst: yi,
        rows: 1,
        nff: nff as u32,
        act: Activation::Silu,
        up_off: 0,
        gate_stride: 0,
        up_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (gi, infr_testkit::f32_bytes(&gate)),
            (ui, infr_testkit::f32_bytes(&up)),
        ],
        yi,
        nff,
    );
    for i in 0..nff {
        assert!(
            (got[i] - want[i]).abs() < 1e-3,
            "gated_act mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `QkNormRope` graph (per-head RMSNorm + RoPE, f32 in → f16 out, positions tensor) must
/// match a host reference (f16 tolerance).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_rope_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd, pos) = (2usize, 8usize, 3usize);
    let (eps, theta, rope_dim) = (1e-6f32, 10000.0f32, 8usize);
    let x: Vec<f32> = (0..nh * hd).map(|i| i as f32 * 0.1 - 0.5).collect();
    let w: Vec<f32> = (0..hd).map(|i| 1.0 + i as f32 * 0.05).collect();
    // host reference: per-head rmsnorm (×w) then split-half NEOX rope
    let mut want = vec![0f32; nh * hd];
    let hf = rope_dim / 2;
    for h in 0..nh {
        let b = h * hd;
        let ss = (0..hd).map(|i| x[b + i] * x[b + i]).sum::<f32>() / hd as f32;
        let s = 1.0 / (ss + eps).sqrt();
        let nrm: Vec<f32> = (0..hd).map(|i| x[b + i] * s * w[i]).collect();
        want[b..b + hd].copy_from_slice(&nrm);
        for p in 0..hf {
            let ang = pos as f32 * theta.powf(-2.0 * p as f32 / rope_dim as f32);
            let (sn, c) = (ang.sin(), ang.cos());
            want[b + p] = nrm[p] * c - nrm[p + hf] * sn;
            want[b + p + hf] = nrm[p] * sn + nrm[p + hf] * c;
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pi = g.input(TensorDesc::new(vec![1], DType::I32));
    let yi = g.output(TensorDesc::new(vec![1, nh, hd], DType::F16));
    g.push(Op::QkNormRope {
        x: xi,
        weight: wi,
        positions: pi,
        dst: yi,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: rope_dim as u32,
        theta,
        eps,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let xb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    let wb = be_.alloc(hd * 4, BufferUsage::Weights).unwrap();
    let pb = be_.alloc(4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    be_.upload(wb.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    be_.upload(pb.as_ref(), &(pos as i32).to_le_bytes())
        .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(pi, pb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut y16 = vec![0u8; nh * hd * 2];
    be_.download(yb.as_ref(), &mut y16).unwrap();
    let got: Vec<f32> = y16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_le_bytes(c).to_f32())
        .collect();
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < 2e-2,
            "qk_norm_rope mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Op::QkNorm` graph with F16 x/dst (llama4's post-rope weightless Q/K L2-norm,
/// in-place on the f16 rope scratch — `x == dst`, exactly the shape `seam/runner/attention.rs`
/// emits on rope layers) must match a host per-head RMSNorm computed on the SAME f16-rounded input.
/// Multi-head (n_head=2) exercises the per-head reduction boundary — the op doesn't
/// distinguish Q from K, just a head count, so this also covers K's `nkv`-headed call.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn qk_norm_f16_inplace_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, hd, eps) = (2usize, 8usize, 1e-6f32);
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let x_f32: Vec<f32> = (0..nh * hd).map(|i| i as f32 * 0.1 - 0.5).collect();
    let w: Vec<f32> = (0..hd).map(|i| 1.0 + i as f32 * 0.05).collect(); // NOT ones — general
    let xb16 = to_f16(&x_f32);
    let x = deq(&xb16); // the f16-rounded input the GPU shader actually reads
    // host reference: per-head rmsnorm(x) * w, on the SAME f16-rounded input.
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let b = h * hd;
        let ss = (0..hd).map(|i| x[b + i] * x[b + i]).sum::<f32>() / hd as f32;
        let s = 1.0 / (ss + eps).sqrt();
        for i in 0..hd {
            want[b + i] = x[b + i] * s * w[i];
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F16));
    let wi = g.weight(TensorDesc::new(vec![hd], DType::F32));
    g.push(Op::QkNorm {
        x: xi,
        weight: Some(wi),
        dst: xi, // in-place — matches the runner's q16/k16 usage exactly
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        eps,
        x_stride: 0,
    });
    let xbuf = be_.alloc(nh * hd * 2, BufferUsage::Activations).unwrap();
    let wbuf = be_.alloc(hd * 4, BufferUsage::Weights).unwrap();
    be_.upload(xbuf.as_ref(), &xb16).unwrap();
    be_.upload(wbuf.as_ref(), bytemuck::cast_slice(&w)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xbuf.as_ref());
    bind.bind(wi, wbuf.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got16 = vec![0u8; nh * hd * 2];
    be_.download(xbuf.as_ref(), &mut got16).unwrap();
    let got = deq(&got16);
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < 2e-2,
            "qk_norm f16 in-place mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Op::Copy` graph with a cross-dtype (f32 src → f16 dst) shape — llama4's NoPE
/// (global) attention layers cast the raw Q/K projection into the f16 rope scratch this way
/// (`seam/runner/attention.rs`, `nope` branch) — must match the f32 values cast to f16, NOT a raw
/// byte copy (which would corrupt every value: f32 is 2x f16's width). Same-dtype `Copy` (the
/// common case elsewhere) is exercised implicitly by every other graph test that uses it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn copy_f32_to_f16_cast_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let n = 37usize; // not a multiple of the dispatch's local size — exercises the tail
    let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.31).sin() * 3.0).collect();
    let want: Vec<f32> = x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![n], DType::F32));
    let yi = g.output(TensorDesc::new(vec![n], DType::F16));
    g.push(Op::Copy {
        src: xi,
        src_off: 0,
        dst: yi,
        dst_off: 0,
        n: n as u32,
    });
    let xb = be_.alloc(n * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(n * 2, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got16 = vec![0u8; n * 2];
    be_.download(yb.as_ref(), &mut got16).unwrap();
    let got: Vec<f32> = got16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| half::f16::from_le_bytes(c).to_f32())
        .collect();
    for i in 0..n {
        assert_eq!(
            got[i], want[i],
            "copy f32->f16 cast mismatch at {i}: got {} want {}",
            got[i], want[i]
        );
    }
}

/// Absolute tolerance for the f16-input `Attention` graphs against their host oracles. Both
/// sides read the SAME f16-rounded q/k/v and accumulate in f32, so only reassociation separates
/// them. A bound near the outputs' own magnitude passes a halved score scale or a dropped
/// causal key; this one fails both on every case these tests run.
const ATTN_VS_HOST_TOL: f32 = 1e-4;

/// A one-op `Attention` graph (GQA, causal, f16 q + f16 KV) must match a host softmax-attention.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attention_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd, pos) = (2usize, 1usize, 8usize, 2usize);
    let kv_len = pos + 1; // causal: query at `pos` attends keys 0..=pos
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let q: Vec<f32> = (0..nh * hd).map(|i| (i as f32 * 0.07).sin()).collect();
    let k: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| (i as f32 * 0.05).cos())
        .collect();
    let v: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| i as f32 * 0.01 - 0.1)
        .collect();
    let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf)); // host uses the same f16-rounded values
    // host GQA softmax attention
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / group;
        let mut sc = vec![0f32; kv_len];
        let mut mx = f32::NEG_INFINITY;
        for (j, scj) in sc.iter_mut().enumerate() {
            let d: f32 = (0..hd)
                .map(|x| qd[h * hd + x] * kd[(j * nkv + kvh) * hd + x])
                .sum();
            *scj = d * scale;
            mx = mx.max(*scj);
        }
        let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
        for (j, &s) in sc.iter().enumerate() {
            let p = (s - mx).exp() / l;
            for x in 0..hd {
                want[h * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
            }
        }
    }
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![1, nh, hd], DType::F16));
    let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let yi = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst: yi,
        rows: 1,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Causal,
        pos: pos as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
    let kb = be_.alloc(kf.len(), BufferUsage::Activations).unwrap();
    let vb = be_.alloc(vf.len(), BufferUsage::Activations).unwrap();
    let yb = be_.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
    be_.upload(qb.as_ref(), &qf).unwrap();
    be_.upload(kb.as_ref(), &kf).unwrap();
    be_.upload(vb.as_ref(), &vf).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(qi, qb.as_ref());
    bind.bind(ki, kb.as_ref());
    bind.bind(vi, vb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; nh * hd];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..nh * hd {
        assert!(
            (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
            "attention mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// A one-op `Softmax` graph (row-wise, with a non-trivial `scale`) must match a host softmax.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn softmax_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim, scale) = (3usize, 300usize, 1.3f32);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| (i as f32 * 0.037).sin() * 5.0)
        .collect();
    let mut want = vec![0f32; rows * dim];
    for r in 0..rows {
        let b = r * dim;
        let row = &x[b..b + dim];
        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
        let mut denom = 0f32;
        for (w, &v) in want[b..b + dim].iter_mut().zip(row) {
            *w = (v * scale - mx).exp();
            denom += *w;
        }
        for w in want[b..b + dim].iter_mut() {
            *w /= denom;
        }
    }
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::Softmax {
        x: xi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        scale,
        scale_buf: None,
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * dim];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * dim {
        assert!(
            (got[i] - want[i]).abs() < 1e-4,
            "softmax mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// `Op::Softmax` with `scale_buf: Some(_)` (the DiffusionGemma denoise perf path — see its doc)
/// must match the SAME host softmax as `scale`, with the scale sourced from a bound 1-element
/// buffer instead of a push constant. Also checks that a plan built ONCE and re-`execute`d with
/// a DIFFERENT `scale_buf` value each time picks up the new scale — the whole point of the
/// mechanism (a cached/replayed plan varying its softmax temperature without a rebuild).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn softmax_dyn_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (rows, dim) = (3usize, 300usize);
    let x: Vec<f32> = (0..rows * dim)
        .map(|i| (i as f32 * 0.037).sin() * 5.0)
        .collect();
    let host_softmax = |scale: f32| -> Vec<f32> {
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            let b = r * dim;
            let row = &x[b..b + dim];
            let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
            let mut denom = 0f32;
            for (w, &v) in want[b..b + dim].iter_mut().zip(row) {
                *w = (v * scale - mx).exp();
                denom += *w;
            }
            for w in want[b..b + dim].iter_mut() {
                *w /= denom;
            }
        }
        want
    };
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, dim], DType::F32));
    let si = g.input(TensorDesc::new(vec![1], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, dim], DType::F32));
    g.push(Op::Softmax {
        x: xi,
        dst: yi,
        rows: rows as u32,
        dim: dim as u32,
        scale: 1.0, // ignored — scale_buf takes over
        scale_buf: Some(si),
    });
    let xb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    let sb = be_.alloc(4, BufferUsage::Staging).unwrap();
    let yb = be_.alloc(rows * dim * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(si, sb.as_ref());
    bind.bind(yi, yb.as_ref());
    // Same compiled plan, replayed with two DIFFERENT scale_buf values — exactly the
    // DiffusionGemma denoise loop's per-step usage (see the denoise call site in
    // `crates/infr-llama/src/seam/runner/denoise.rs`).
    for &scale in &[1.3f32, 0.42f32] {
        be_.upload(sb.as_ref(), &scale.to_le_bytes()).unwrap();
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * dim];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_softmax(scale);
        for i in 0..rows * dim {
            assert!(
                (got[i] - want[i]).abs() < 1e-4,
                "softmax_dyn mismatch at scale={scale} i={i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// DiffusionGemma Phase-B: the FULL in-graph self-conditioning subgraph (softmax → soft-embed
/// matmul → scale → rmsnorm → gate/up linears → gated-GELU → down linear — the exact op
/// sequence `seam/runner/build.rs`'s `build_graph` emits for a SC-on denoise step) at small
/// synthetic dims, compared against a host reference computed against the SAME f16-rounded weights
/// (isolating the graph WIRING/layout from f16 rounding noise, like `linear_graph_matches_host`).
/// This is "one SC denoise step" in miniature — the real model's SC block is this identical op
/// sequence at production sizes (ne/vocab/nff/canvas_length), just with GGUF-loaded weights.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn diffusion_gemma_sc_subgraph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (cc, vocab, ne, nff) = (4usize, 512usize, 128usize, 256usize);
    let eps = 1e-6f32;
    let scale = 1.0f32; // production always premultiplies temp_inv on the host (see seam.rs)

    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };

    let sc_logits: Vec<f32> = (0..cc * vocab)
        .map(|i| (i as f32 * 0.0131).sin() * 4.0)
        .collect();
    let embt: Vec<f32> = (0..ne * vocab)
        .map(|i| (i as f32 * 0.0007).cos() * 0.3)
        .collect();
    let gate_w: Vec<f32> = (0..nff * ne)
        .map(|i| (i as f32 * 0.0011).sin() * 0.2)
        .collect();
    let up_w: Vec<f32> = (0..nff * ne)
        .map(|i| (i as f32 * 0.0017).cos() * 0.2)
        .collect();
    let down_w: Vec<f32> = (0..ne * nff)
        .map(|i| (i as f32 * 0.0013).sin() * 0.2)
        .collect();
    let pre_norm: Vec<f32> = (0..ne).map(|i| 1.0 + i as f32 * 0.01).collect();

    // Host uses the SAME f16-rounded weights the GPU reads (isolates wiring, not rounding).
    let (embt16, gate16, up16, down16) = (
        to_f16(&embt),
        to_f16(&gate_w),
        to_f16(&up_w),
        to_f16(&down_w),
    );
    let (embq, gateq, upq, downq) = (deq(&embt16), deq(&gate16), deq(&up16), deq(&down16));

    let mut want = vec![0f32; cc * ne];
    for r in 0..cc {
        let row = &sc_logits[r * vocab..(r + 1) * vocab];
        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
        let mut probs = vec![0f32; vocab];
        let mut denom = 0f32;
        for (p, &v) in probs.iter_mut().zip(row) {
            *p = (v * scale - mx).exp();
            denom += *p;
        }
        for p in probs.iter_mut() {
            *p /= denom;
        }
        // soft = probs @ embT — embq is [ne, vocab] row-major (Op::Linear's weight layout).
        let mut soft = vec![0f32; ne];
        for (e, s) in soft.iter_mut().enumerate() {
            let erow = &embq[e * vocab..(e + 1) * vocab];
            *s = probs.iter().zip(erow).map(|(&p, &w)| p * w).sum::<f32>() * (ne as f32).sqrt();
        }
        let ms: f32 = soft.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        let normed: Vec<f32> = soft
            .iter()
            .zip(&pre_norm)
            .map(|(&x, &w)| x * inv * w)
            .collect();
        let mut gv = vec![0f32; nff];
        let mut uv = vec![0f32; nff];
        for f in 0..nff {
            let grow = &gateq[f * ne..(f + 1) * ne];
            let urow = &upq[f * ne..(f + 1) * ne];
            gv[f] = grow.iter().zip(&normed).map(|(&w, &x)| w * x).sum();
            uv[f] = urow.iter().zip(&normed).map(|(&w, &x)| w * x).sum();
        }
        let act: Vec<f32> = gv
            .iter()
            .zip(&uv)
            .map(|(&gd, &ud)| {
                let gelu = 0.5 * gd * (1.0 + (0.797_884_6 * (gd + 0.044715 * gd * gd * gd)).tanh());
                gelu * ud
            })
            .collect();
        for (e, w_row) in want[r * ne..(r + 1) * ne].iter_mut().enumerate() {
            let drow = &downq[e * nff..e * nff + nff];
            *w_row = drow.iter().zip(&act).map(|(&w, &a)| w * a).sum();
        }
    }

    let mut g = Graph::new();
    let logits_i = g.input(TensorDesc::new(vec![cc, vocab], DType::F32));
    let embt_i = g.weight(TensorDesc::new(vec![ne, vocab], DType::F16));
    let pre_norm_i = g.weight(TensorDesc::new(vec![ne], DType::F32));
    let gate_i = g.weight(TensorDesc::new(vec![nff, ne], DType::F16));
    let up_i = g.weight(TensorDesc::new(vec![nff, ne], DType::F16));
    let down_i = g.weight(TensorDesc::new(vec![ne, nff], DType::F16));
    let sig_i = g.output(TensorDesc::new(vec![cc, ne], DType::F32));

    let probs_i = g.internal(TensorDesc::new(vec![cc, vocab], DType::F32));
    g.push(Op::Softmax {
        x: logits_i,
        dst: probs_i,
        rows: cc as u32,
        dim: vocab as u32,
        scale,
        scale_buf: None,
    });
    let soft_i = g.internal(TensorDesc::new(vec![cc, ne], DType::F32));
    g.push(Op::Linear {
        x: probs_i,
        weight: embt_i,
        dst: soft_i,
        m: cc as u32,
        in_f: vocab as u32,
        out_f: ne as u32,
        w_off: 0,
    });
    g.push(Op::Scale {
        x: soft_i,
        dst: soft_i,
        s: (ne as f32).sqrt(),
        n: (cc * ne) as u32,
    });
    let normed_i = g.internal(TensorDesc::new(vec![cc, ne], DType::F32));
    g.push(Op::RmsNorm {
        x: soft_i,
        weight: pre_norm_i,
        dst: normed_i,
        rows: cc as u32,
        dim: ne as u32,
        eps,
    });
    let g_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    let u_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    g.push(Op::Linear {
        x: normed_i,
        weight: gate_i,
        dst: g_i,
        m: cc as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: normed_i,
        weight: up_i,
        dst: u_i,
        m: cc as u32,
        in_f: ne as u32,
        out_f: nff as u32,
        w_off: 0,
    });
    let act_i = g.internal(TensorDesc::new(vec![cc, nff], DType::F32));
    g.push(Op::GatedAct {
        gate: g_i,
        up: u_i,
        dst: act_i,
        rows: cc as u32,
        nff: nff as u32,
        act: Activation::Gelu,
        up_off: 0,
        gate_stride: 0,
        up_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: act_i,
        weight: down_i,
        dst: sig_i,
        m: cc as u32,
        in_f: nff as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let logits_b = be_.alloc(cc * vocab * 4, BufferUsage::Activations).unwrap();
    let embt_b = be_.alloc(embt16.len(), BufferUsage::Weights).unwrap();
    let pre_norm_b = be_.alloc(ne * 4, BufferUsage::Weights).unwrap();
    let gate_b = be_.alloc(gate16.len(), BufferUsage::Weights).unwrap();
    let up_b = be_.alloc(up16.len(), BufferUsage::Weights).unwrap();
    let down_b = be_.alloc(down16.len(), BufferUsage::Weights).unwrap();
    let sig_b = be_.alloc(cc * ne * 4, BufferUsage::Activations).unwrap();
    be_.upload(logits_b.as_ref(), bytemuck::cast_slice(&sc_logits))
        .unwrap();
    be_.upload(embt_b.as_ref(), &embt16).unwrap();
    be_.upload(pre_norm_b.as_ref(), bytemuck::cast_slice(&pre_norm))
        .unwrap();
    be_.upload(gate_b.as_ref(), &gate16).unwrap();
    be_.upload(up_b.as_ref(), &up16).unwrap();
    be_.upload(down_b.as_ref(), &down16).unwrap();

    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(logits_i, logits_b.as_ref());
    bind.bind(embt_i, embt_b.as_ref());
    bind.bind(pre_norm_i, pre_norm_b.as_ref());
    bind.bind(gate_i, gate_b.as_ref());
    bind.bind(up_i, up_b.as_ref());
    bind.bind(down_i, down_b.as_ref());
    bind.bind(sig_i, sig_b.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; cc * ne];
    be_.download(sig_b.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();

    let cos = |a: &[f32], b: &[f32]| -> f64 {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    for r in 0..cc {
        let (w, g_) = (&want[r * ne..(r + 1) * ne], &got[r * ne..(r + 1) * ne]);
        let c = cos(w, g_);
        println!("diffusion_gemma_sc_subgraph_matches_host: row {r} cosine={c:.5}");
        assert!(c > 0.99, "row {r}: SC subgraph cosine too low: {c}");
    }
}

/// Small-m attention through the split-K path (rows 2..63, kv_len > chunk — the SHORT TURN
/// suffix-prefill shape): every row's output must match a host oracle with the PER-ROW causal
/// bound (row r attends keys 0..=pos+r), full-causal and sliding-window. rows=17 also covers
/// the 9..63 band; kv_len=300 > chunk (=64) forces the split route, not the scalar fallback.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_small_m_split_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    // kv=300 exercises the per-row split grid; kv=8300 with rows >= 12 exercises the
    // rows-BATCHED tier (attn_partial_mrows_c256) — including a short last row-group (17 =
    // 4+4+4+4+1) and a windowed case. (Flash needs Internal q/dst, so raw-input graphs like
    // these always take the split family.)
    for (rows, window, kv_len) in [
        (2usize, 0usize, 300usize),
        (5, 0, 300),
        (8, 0, 300),
        (17, 0, 300),
        (4, 128, 300),
        (17, 0, 8300),
        (40, 0, 8300),
        (13, 256, 8300),
    ] {
        let pos = kv_len - rows; // the suffix occupies the last `rows` positions
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| (i as f32 * 0.03).sin())
            .collect();
        let k: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| (i as f32 * 0.011).cos())
            .collect();
        let v: Vec<f32> = (0..kv_len * nkv * hd)
            .map(|i| ((i % 173) as f32) * 0.011 - 0.9)
            .collect();
        let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
        let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));
        // host oracle: per-row causal end pos+r+1, window lo = max(0, end - window)
        let mut want = vec![0f32; rows * nh * hd];
        for r0 in 0..rows {
            let end = pos + r0 + 1;
            let lo = if window > 0 && end > window {
                end - window
            } else {
                0
            };
            for h in 0..nh {
                let kvh = h / group;
                let mut sc = vec![0f32; end - lo];
                let mut mx = f32::NEG_INFINITY;
                for (jj, scj) in sc.iter_mut().enumerate() {
                    let j = lo + jj;
                    let d: f32 = (0..hd)
                        .map(|x| qd[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                        .sum();
                    *scj = d * scale;
                    mx = mx.max(*scj);
                }
                let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                for (jj, &s) in sc.iter().enumerate() {
                    let j = lo + jj;
                    let p = (s - mx).exp() / l;
                    for x in 0..hd {
                        want[(r0 * nh + h) * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
                    }
                }
            }
        }
        let mut g = Graph::new();
        let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: yi,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: if window > 0 {
                AttnMask::SlidingWindow(window)
            } else {
                AttnMask::Causal
            },
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
        let kb = be_.alloc(kf.len(), BufferUsage::Activations).unwrap();
        let vb = be_.alloc(vf.len(), BufferUsage::Activations).unwrap();
        let yb = be_
            .alloc(rows * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        be_.upload(qb.as_ref(), &qf).unwrap();
        be_.upload(kb.as_ref(), &kf).unwrap();
        be_.upload(vb.as_ref(), &vf).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qi, qb.as_ref());
        bind.bind(ki, kb.as_ref());
        bind.bind(vi, vb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * nh * hd];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * nh * hd {
            assert!(
                (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
                "small-m attention mismatch rows={rows} window={window} at {i} \
                 (row {} head {}): got {} want {}",
                i / (nh * hd),
                (i / hd) % nh,
                got[i],
                want[i]
            );
        }
    }
}

/// DiffusionGemma canvas attention (`AttnMask::Canvas`, every row attends `[lo, kv_len)`) at a
/// `kv_len` whose old `kv_len / CANVAS_CHUNK_N` chunk passed the partial kernel's score array,
/// against the host reference.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_canvas_long_span_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (nh, nkv, hd, rows) = (2usize, 1usize, 64usize, 4usize);
    let kv_len = ATTN_PARTIAL_MAX_CHUNK * be_.tuning().canvas_chunks + 128;
    let lo = 40usize;
    let scale = 1.0 / (hd as f32).sqrt();
    let to_f16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect()
    };
    let deq = |b: &[u8]| -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_le_bytes(c).to_f32())
            .collect()
    };
    let q: Vec<f32> = (0..rows * nh * hd)
        .map(|i| (i as f32 * 0.03).sin())
        .collect();
    let k: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| (i as f32 * 0.011).cos())
        .collect();
    let v: Vec<f32> = (0..kv_len * nkv * hd)
        .map(|i| ((i % 173) as f32) * 0.011 - 0.9)
        .collect();
    let (qf, kf, vf) = (to_f16(&q), to_f16(&k), to_f16(&v));
    let (qd, kd, vd) = (deq(&qf), deq(&kf), deq(&vf));
    let group = nh / nkv;
    let mut want = vec![0f32; rows * nh * hd];
    for r0 in 0..rows {
        for h in 0..nh {
            let kvh = h / group;
            let sc: Vec<f32> = (lo..kv_len)
                .map(|j| {
                    (0..hd)
                        .map(|x| qd[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
            for (jj, &s) in sc.iter().enumerate() {
                let p = (s - mx).exp() / l;
                for x in 0..hd {
                    want[(r0 * nh + h) * hd + x] += p * vd[((lo + jj) * nkv + kvh) * hd + x];
                }
            }
        }
    }
    let mut g = Graph::new();
    let qi = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
    let ki = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let vi = g.input(TensorDesc::new(vec![kv_len, nkv, hd], DType::F16));
    let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
    g.push(Op::Attention {
        q: qi,
        k_cache: ki,
        v_cache: vi,
        dst: yi,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale,
        mask: AttnMask::Canvas { lo },
        pos: (kv_len - rows) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let up = |b: &[u8]| {
        let buf = be_.alloc(b.len(), BufferUsage::Activations).unwrap();
        be_.upload(buf.as_ref(), b).unwrap();
        buf
    };
    let (qb, kb, vb) = (up(&qf), up(&kf), up(&vf));
    let yb = be_
        .alloc(rows * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(qi, qb.as_ref());
    bind.bind(ki, kb.as_ref());
    bind.bind(vi, vb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * nh * hd];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * nh * hd {
        assert!(
            (got[i] - want[i]).abs() < ATTN_VS_HOST_TOL,
            "canvas attention kv_len={kv_len} at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// Prefill attention over a planar Q8_0 KV cache runs on the dequantised f16 scratch, and the
/// coopmat tiers read it in whole K/V tiles past `kv_len` (hd=128 takes the flash tier, hd=64
/// the non-FA tier). With `kv_len` off every tile boundary, a scratch sized to `kv_len` alone
/// is read past its end; the recorder's debug assertions on the K/V extent are what fail
/// here. A scratch that covers the tiles but leaves the pad unwritten fails on the output: a
/// debug build fills `alloc_uninit` buffers with NaN, and a NaN V row times its zero softmax
/// weight is NaN. Both checks need a debug build: in release the out-of-bounds read returns
/// whatever the device gives, so the output comparison alone cannot be relied on.
#[test]
#[ignore = "requires a Vulkan GPU with cooperative matrix"]
fn attention_q8_kv_prefill_off_tile_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !crate::test_has_f16_coopmat(&be_, "attention_q8_kv_prefill_off_tile_matches_host") {
        return;
    }
    let (rows, kv_len, nh, nkv) = (64usize, 300usize, 4usize, 2usize);
    // Room for the non-FA tier's 256-row padded read, so its gate (and flash's) holds.
    let cap_rows = kv_len.div_ceil(256) * 256;
    let pos = kv_len - rows;
    let group = nh / nkv;
    for hd in [128usize, 64] {
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..rows * nh * hd)
            .map(|i| half::f16::from_f32((i as f32 * 0.03).sin()).to_f32())
            .collect();
        let qf: Vec<u8> = q
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect();
        // Rows past kv_len stay zero, like a freshly allocated cache.
        let mut k = vec![0f32; cap_rows * nkv * hd];
        let mut v = vec![0f32; cap_rows * nkv * hd];
        for i in 0..kv_len * nkv * hd {
            k[i] = (i as f32 * 0.011).cos();
            v[i] = ((i % 173) as f32) * 0.011 - 0.9;
        }
        // Planar Q8_0 (store_q8.comp): int8 codes for all `cap` elements, then one f16 scale
        // per 32-element block.
        let planar = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let blocks = q8_0(x);
            let cap = x.len();
            let mut out = vec![0u8; cap + cap / 32 * 2];
            for (b, blk) in blocks.chunks(34).enumerate() {
                out[cap + b * 2..cap + b * 2 + 2].copy_from_slice(&blk[..2]);
                out[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
            }
            (out, deq_q8(&blocks))
        };
        let (kq, kd) = planar(&k);
        let (vq, vd) = planar(&v);
        let mut want = vec![0f32; rows * nh * hd];
        for r0 in 0..rows {
            let end = pos + r0 + 1;
            for h in 0..nh {
                let kvh = h / group;
                let sc: Vec<f32> = (0..end)
                    .map(|j| {
                        (0..hd)
                            .map(|x| q[(r0 * nh + h) * hd + x] * kd[(j * nkv + kvh) * hd + x])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let mx = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
                let l: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                for (j, &s) in sc.iter().enumerate() {
                    let p = (s - mx).exp() / l;
                    for x in 0..hd {
                        want[(r0 * nh + h) * hd + x] += p * vd[(j * nkv + kvh) * hd + x];
                    }
                }
            }
        }
        // The coopmat tiers need row-padded (Internal) q and dst, so route through copies.
        let n = rows * nh * hd;
        let mut g = Graph::new();
        let qin = g.input(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let qi = g.internal(TensorDesc::new(vec![rows, nh, hd], DType::F16));
        let ki = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::Q8_0));
        let vi = g.input(TensorDesc::new(vec![cap_rows, nkv, hd], DType::Q8_0));
        let di = g.internal(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g.push(Op::Copy {
            src: qin,
            src_off: 0,
            dst: qi,
            dst_off: 0,
            n: n as u32,
        });
        g.push(Op::Attention {
            q: qi,
            k_cache: ki,
            v_cache: vi,
            dst: di,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale,
            mask: AttnMask::Causal,
            pos: pos as u32,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Copy {
            src: di,
            src_off: 0,
            dst: yi,
            dst_off: 0,
            n: n as u32,
        });
        let qb = be_.alloc(qf.len(), BufferUsage::Activations).unwrap();
        let kb = be_.alloc(kq.len(), BufferUsage::KvCache).unwrap();
        let vb = be_.alloc(vq.len(), BufferUsage::KvCache).unwrap();
        let yb = be_.alloc(n * 4, BufferUsage::Activations).unwrap();
        be_.upload(qb.as_ref(), &qf).unwrap();
        be_.upload(kb.as_ref(), &kq).unwrap();
        be_.upload(vb.as_ref(), &vq).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(qin, qb.as_ref());
        bind.bind(ki, kb.as_ref());
        bind.bind(vi, vb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; n];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..n {
            assert!(
                (got[i] - want[i]).abs() < 5e-3,
                "q8 KV prefill attention hd={hd} mismatch at {i} (row {} head {}): got {} \
                 want {}",
                i / (nh * hd),
                (i / hd) % nh,
                got[i],
                want[i]
            );
        }
    }
}

/// Without `shaderFloat16` an f16-weight decode `Linear→Add` must stay unfused: the fused GEMV
/// (`native_gemv_f16_anyk_res.comp`) does f16 arithmetic the device was not created with. The pair
/// must still match the host, and the fused kernel must never have been built.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn f16_linear_add_stays_unfused_without_shader_float16() {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.f16 = false;
    let Some(be_) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return; // no GPU — self-skip
    };
    assert!(!be_.caps().f16, "`f16 = false` must clear caps.f16");
    let (in_f, out_f) = (64usize, 32usize);
    let x: Vec<f32> = (0..in_f).map(|i| i as f32 * 0.05 - 1.6).collect();
    let w: Vec<f32> = (0..out_f * in_f).map(|i| (i as f32 * 0.03).sin()).collect();
    let res: Vec<f32> = (0..out_f).map(|i| i as f32 * 0.25 - 4.0).collect();
    let wf16 = infr_testkit::f16_bytes(&w);
    let proj = infr_testkit::ref_linear(
        &x,
        &infr_testkit::dequant_oracle(DType::F16, &wf16),
        1,
        in_f,
        out_f,
    );
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
    let ri = g.input(TensorDesc::new(vec![1, out_f], DType::F32));
    let yi = g.internal(TensorDesc::new(vec![1, out_f], DType::F32));
    let oi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: yi,
        b: ri,
        dst: oi,
        n: out_f as u32,
    });
    let got = infr_testkit::run_graph(
        &be_,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, wf16),
            (ri, infr_testkit::f32_bytes(&res)),
        ],
        oi,
        out_f,
    );
    for o in 0..out_f {
        let want = proj[o] + res[o];
        assert!(
            (got[o] - want).abs() < 1e-2,
            "linear+add mismatch at {o}: got {} want {want}",
            got[o]
        );
    }
    assert!(
        !be_.shared
            .kernels
            .lock()
            .unwrap()
            .contains_key("native_gemv_f16_anyk_res"),
        "the f16 Linear+Add fused onto native_gemv_f16_anyk_res.comp on a device without \
        shaderFloat16"
    );
}

/// The int8 decode GEMV's opt-in knobs must never route a shape onto a build that does not
/// exist: `mmv_mrow.m4=false` (no residual twin outside `m4`) on a fused decode `Linear→Add`, and
/// `mmv_mw.fuse_quant` (Q4_K/Q6_K builds only) on a default-set dtype outside that pair,
/// fused and plain. Each must run and match the host.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn int8_decode_knobs_never_request_a_missing_build() {
    type Knob = fn(&mut infr_core::config::VulkanCfg);
    let cases: [(&str, Knob, DType); 2] = [
        (
            "mmv_mrow.m4 off",
            |v| v.tune.pin("mmv_mrow.m4", "false"),
            DType::Q4K,
        ),
        (
            "mmv_mw.fuse_quant",
            |v| v.tune.pin("mmv_mw.fuse_quant", "true"),
            DType::Q2K,
        ),
    ];
    // Above `mmv_mw_choice`'s size floor, so the int8 tier is the one taken.
    let (in_f, out_f) = (2048usize, 1024usize);
    for (name, knob, dt) in cases {
        let mut cfg = crate::test_config();
        knob(&mut cfg.kernels.vulkan);
        let Some(be_) =
            infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
        else {
            return; // no GPU — self-skip
        };
        if !be_.caps().i8_dot {
            infr_testkit::note_skip(&format_args!(
                "{name}: the int8 decode tier needs packed int8 dot"
            ));
            continue;
        }
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(dt);
        // 0x00..=0x3F keeps every f16 scale finite and small.
        let wb: Vec<u8> = (0..out_f * in_f / blk_elems * blk_bytes)
            .map(|i| ((i.wrapping_mul(2654435761) >> 7) % 0x40) as u8)
            .collect();
        let x: Vec<f32> = (0..in_f)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.021)
            .collect();
        let res: Vec<f32> = (0..out_f).map(|i| (i % 7) as f32 - 3.0).collect();
        let proj =
            infr_testkit::ref_linear(&x, &infr_testkit::dequant_oracle(dt, &wb), 1, in_f, out_f);
        for fused in [true, false] {
            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], dt));
            let ri = g.input(TensorDesc::new(vec![1, out_f], DType::F32));
            let oi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
            let yi = if fused {
                g.internal(TensorDesc::new(vec![1, out_f], DType::F32))
            } else {
                oi
            };
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: yi,
                m: 1,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            if fused {
                g.push(Op::Add {
                    a: yi,
                    b: ri,
                    dst: oi,
                    n: out_f as u32,
                });
            }
            let got = infr_testkit::run_graph(
                &be_,
                &g,
                &[
                    (xi, infr_testkit::f32_bytes(&x)),
                    (wi, wb.clone()),
                    (ri, infr_testkit::f32_bytes(&res)),
                ],
                oi,
                out_f,
            );
            let want: Vec<f32> = (0..out_f)
                .map(|o| proj[o] + if fused { res[o] } else { 0.0 })
                .collect();
            let rms =
                (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            let worst = got.iter().zip(&want).fold(0f64, |a, (g, w)| {
                infr_testkit::nan_max64(a, (*g as f64 - *w as f64).abs())
            });
            assert!(
                worst / rms < 2e-2,
                "{name} {dt:?} fused={fused}: {:.2e} of the output RMS off the host",
                worst / rms
            );
        }
    }
}

/// A Q8_0 weight's raw block bytes for an `[out_f, in_f]` matrix.
fn q8_weight_bytes(out_f: usize, in_f: usize) -> Vec<u8> {
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.011)
        .collect();
    q8_0(&w)
}

/// A `Linear(m, in_f -> out_f)` with a Q8_0 weight followed by `Add(residual)`, the fused pair
/// under test: `(graph, x, weight, residual, output)`.
fn linear_add_graph(
    m: usize,
    in_f: usize,
    out_f: usize,
) -> (Graph, TensorId, TensorId, TensorId, TensorId) {
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::Q8_0));
    let yi = g.internal(TensorDesc::new(vec![m, out_f], DType::F32));
    let ri = g.input(TensorDesc::new(vec![m, out_f], DType::F32));
    let oi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    g.push(Op::Add {
        a: ri,
        b: yi,
        dst: oi,
        n: (m * out_f) as u32,
    });
    (g, xi, wi, ri, oi)
}

fn linear_test_cfg(fuse_add: bool) -> infr_core::config::Config {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.fuse_add = fuse_add;
    // Keep the int8 multi-row GEMVs and the dense non-coopmat mmq GEMM on the residual builds
    // for every row band (`1`, `2..8`, `9..16`, `>16`) instead of a tuning-row detour.
    cfg.kernels.vulkan.coopmat = false;
    cfg.kernels.vulkan.tune.pin("mmv_mrow.min_elems", "0");
    cfg.kernels.vulkan.tune.pin("mmv_mrow.min_m", "2");
    cfg.kernels.vulkan.tune.pin("mmv_mw.min_elems", "0");
    cfg.kernels.vulkan.tune.pin("mmv_mrow.max_m", "16");
    cfg.kernels.vulkan.tune.pin("gemm.mmq_lo@q8_0", "false");
    cfg
}

fn bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Fused `Linear + Add` on resident Q8_0 weights matches the unfused Linear followed by Add
/// bit for bit at decode (`m = 1`), the multi-row GEMV bands (`m = 2..8`, `9..16`) and the
/// dense prefill mmq GEMM (`m > 16`), and dispatches a `-DUSE_RES` kernel for each shape.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn fused_linear_add_matches_unfused_for_every_row_band() {
    let fused_be = VulkanBackend::new_with(Arc::new(linear_test_cfg(true))).ok();
    let plain_be = VulkanBackend::new_with(Arc::new(linear_test_cfg(false))).ok();
    let (Some(be_fused), Some(be_plain)) = (fused_be, plain_be) else {
        infr_testkit::note_skip(&"no Vulkan-capable GPU");
        return;
    };
    let (in_f, out_f) = (256usize, 64usize);
    let wbytes = q8_weight_bytes(out_f, in_f);
    for m in [1usize, 2, 4, 8, 9, 16, 17] {
        let (g, xi, wi, ri, oi) = linear_add_graph(m, in_f, out_f);
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| (i % 23) as f32 * 0.02 - 0.3)
            .collect();
        let res: Vec<f32> = (0..m * out_f)
            .map(|i| (i % 11) as f32 * 0.05 - 0.2)
            .collect();
        let bindings = [
            (xi, infr_testkit::f32_bytes(&x)),
            (wi, wbytes.clone()),
            (ri, infr_testkit::f32_bytes(&res)),
        ];
        let fused = infr_testkit::run_graph(&be_fused, &g, &bindings, oi, m * out_f);
        let plain = infr_testkit::run_graph(&be_plain, &g, &bindings, oi, m * out_f);
        assert!(
            bit_equal(&fused, &plain),
            "resident Q8_0 m={m}: fused Linear+Add differs from unfused Linear + Add"
        );
        let built = be_fused.built_kernel_names();
        assert!(
            built.iter().any(|k| k.ends_with("_res")),
            "resident Q8_0 m={m}: no residual build was dispatched: {built:?}"
        );
    }
}

/// Run a `Linear + Add` graph over a dense-streamed Q8_0 weight and return the output plus the
/// kernels the backend built.
fn run_streamed_linear_add(
    fuse_add: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    x: &[f32],
    res: &[f32],
    wbytes: &[u8],
) -> Option<(Vec<f32>, Vec<&'static str>)> {
    use crate::pager::{DenseBytes, DensePagerLayout, DensePoolSpec, DenseSource};
    let cfg = linear_test_cfg(fuse_add);
    let be_ = VulkanBackend::new_with(Arc::new(cfg)).ok()?;
    let (g, xi, wi, ri, oi) = linear_add_graph(m, in_f, out_f);
    let stride = crate::linear::dense_stream_slot_stride(DType::Q8_0, wbytes.len());
    be_.init_dense_pager(DensePagerLayout {
        pools: vec![DensePoolSpec {
            dtype: DType::Q8_0,
            slot_bytes: stride,
            n_slots: 1,
            n_blocks: 1,
            host: None,
        }],
        ring_bytes: 2 * stride,
    })
    .unwrap();
    let placeholder = be_.alloc(4, BufferUsage::Weights).unwrap();
    let src: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(wbytes.to_vec());
    be_.register_dense_stream(
        0,
        crate::pager::buffer_identity(placeholder.as_ref()),
        DenseSource {
            bytes: DenseBytes::Mmap(vec![src]),
            block_id: 0,
        },
    )
    .unwrap();
    let xb = be_.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be_.upload(xb.as_ref(), &infr_testkit::f32_bytes(x))
        .unwrap();
    let rb = be_.alloc(res.len() * 4, BufferUsage::Activations).unwrap();
    be_.upload(rb.as_ref(), &infr_testkit::f32_bytes(res))
        .unwrap();
    let ob = be_.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(xi, xb.as_ref());
    bindings.bind(wi, placeholder.as_ref());
    bindings.bind(ri, rb.as_ref());
    bindings.bind(oi, ob.as_ref());
    let plan = be_.compile(&g).expect("compile streamed Linear+Add graph");
    be_.execute(plan.as_ref(), &bindings)
        .expect("execute streamed Linear+Add graph");
    let mut out = vec![0f32; m * out_f];
    be_.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    let built = be_.built_kernel_names();
    Some((out, built))
}

/// Fused `Linear + Add` over a dense-streamed Q8_0 weight (decode, the multi-row GEMV bands and
/// the prefill mmq GEMM) matches the unfused pair bit for bit and dispatches a `-DUSE_RES` kernel.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn fused_linear_add_matches_unfused_over_a_streamed_weight() {
    let (in_f, out_f) = (256usize, 64usize);
    let wbytes = q8_weight_bytes(out_f, in_f);
    for m in [1usize, 2, 4, 8, 9, 16, 17] {
        let x: Vec<f32> = (0..m * in_f)
            .map(|i| (i % 29) as f32 * 0.03 - 0.4)
            .collect();
        let res: Vec<f32> = (0..m * out_f)
            .map(|i| (i % 13) as f32 * 0.04 - 0.1)
            .collect();
        let (Some((fused, built)), Some((plain, _))) = (
            run_streamed_linear_add(true, m, in_f, out_f, &x, &res, &wbytes),
            run_streamed_linear_add(false, m, in_f, out_f, &x, &res, &wbytes),
        ) else {
            infr_testkit::note_skip(&"no Vulkan-capable GPU");
            return;
        };
        assert!(
            bit_equal(&fused, &plain),
            "streamed Q8_0 m={m}: fused Linear+Add differs from unfused Linear + Add"
        );
        assert!(
            built.iter().any(|k| k.ends_with("_res")),
            "streamed Q8_0 m={m}: no residual build was dispatched: {built:?}"
        );
    }
}

/// Static multi-row `Op::Rope` and `Op::QkNormRope` honour non-unit position strides (such as
/// compressed-KV / QSA `block_pos = [p0, p0 + kpool, ...]`) and match `ops::tests::host_rope` per row.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn strided_rope_and_qk_norm_rope_positions_match_cpu() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    let (rows, n_head, hd, rd, theta, eps) = (4usize, 2usize, 8usize, 8usize, 20_000.0f32, 1e-5);
    let row_elems = n_head * hd;
    let x_vals: Vec<f32> = (0..rows * row_elems)
        .map(|i| ((i * 19 % 31) as f32 - 15.0) * 0.1)
        .collect();
    let nw_vals: Vec<f32> = (0..hd).map(|i| 0.8 + i as f32 * 0.05).collect();
    let pos_vals = [2i32, 6, 10, 14];
    let pos_bytes: Vec<u8> = pos_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut g_rope = Graph::new();
    let rx = g_rope.input(TensorDesc::new(vec![rows, row_elems], DType::F32));
    let rpos = g_rope.input(TensorDesc::new(vec![rows], DType::I32));
    let rdst = g_rope.output(TensorDesc::new(vec![rows, row_elems], DType::F32));
    g_rope.push(Op::Rope {
        x: rx,
        positions: rpos,
        dst: rdst,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta,
        freq_factors: None,
        neox: false,
        backward: false,
        x_stride: 0,
        x_off: 0,
        bias: None,
    });
    let r_bind = [
        (rx, infr_testkit::f32_bytes(&x_vals)),
        (rpos, pos_bytes.clone()),
    ];
    let vk_rope = infr_testkit::run_graph(&vk, &g_rope, &r_bind, rdst, rows * row_elems);
    let host_rope_out: Vec<f32> = (0..rows)
        .flat_map(|r| {
            crate::ops::tests::host_rope(
                &x_vals[r * row_elems..(r + 1) * row_elems],
                1,
                n_head,
                hd,
                rd,
                theta,
                pos_vals[r] as usize,
                None,
                false,
                false,
            )
        })
        .collect();
    let rope_err = vk_rope
        .iter()
        .zip(&host_rope_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(rope_err < 1e-4, "strided Op::Rope max |diff| {rope_err:e}");

    let mut g_qk = Graph::new();
    let qx = g_qk.input(TensorDesc::new(vec![rows, row_elems], DType::F32));
    let qnw = g_qk.weight(TensorDesc::new(vec![hd], DType::F32));
    let qpos = g_qk.input(TensorDesc::new(vec![rows], DType::I32));
    let qdst = g_qk.output(TensorDesc::new(vec![rows, row_elems], DType::F16));
    g_qk.push(Op::QkNormRope {
        x: qx,
        weight: qnw,
        positions: qpos,
        dst: qdst,
        rows: rows as u32,
        n_head: n_head as u32,
        head_dim: hd as u32,
        rope_dim: rd as u32,
        theta,
        eps,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    let host_qk: Vec<f32> = (0..rows)
        .flat_map(|r| {
            let mut normed = vec![0.0f32; row_elems];
            for h in 0..n_head {
                let s = &x_vals[r * row_elems + h * hd..r * row_elems + (h + 1) * hd];
                let ms = s.iter().map(|v| v * v).sum::<f32>() / hd as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for i in 0..hd {
                    normed[h * hd + i] = s[i] * inv * nw_vals[i];
                }
            }
            crate::ops::tests::host_rope(
                &normed,
                1,
                n_head,
                hd,
                rd,
                theta,
                pos_vals[r] as usize,
                None,
                true,
                false,
            )
        })
        .collect();
    let qxb = vk
        .alloc(rows * row_elems * 4, BufferUsage::Activations)
        .unwrap();
    vk.upload(qxb.as_ref(), &infr_testkit::f32_bytes(&x_vals))
        .unwrap();
    let qnwb = vk.alloc(hd * 4, BufferUsage::Weights).unwrap();
    vk.upload(qnwb.as_ref(), &infr_testkit::f32_bytes(&nw_vals))
        .unwrap();
    let qposb = vk.alloc(rows * 4, BufferUsage::Staging).unwrap();
    vk.upload(qposb.as_ref(), &pos_bytes).unwrap();
    let qdstb = vk
        .alloc(rows * row_elems * 2, BufferUsage::Readback)
        .unwrap();
    let mut bind = Bindings::new();
    bind.bind(qx, qxb.as_ref());
    bind.bind(qnw, qnwb.as_ref());
    bind.bind(qpos, qposb.as_ref());
    bind.bind(qdst, qdstb.as_ref());
    let plan = vk.compile(&g_qk).unwrap();
    vk.execute(plan.as_ref(), &bind).unwrap();
    let mut q_raw = vec![0u8; rows * row_elems * 2];
    vk.download(qdstb.as_ref(), &mut q_raw).unwrap();
    let vk_qk: Vec<f32> = q_raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes(*c).to_f32())
        .collect();
    let qk_err = vk_qk
        .iter()
        .zip(&host_qk)
        .map(|(a, b)| (a - half::f16::from_f32(*b).to_f32()).abs())
        .fold(0.0f32, f32::max);
    assert!(
        qk_err < 2e-3,
        "strided Op::QkNormRope max |diff| {qk_err:e}"
    );
}
