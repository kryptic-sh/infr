//! The activation gates.

use super::*;

fn gated_test(act: infr_core::graph::Activation, up_off: usize, seed: u64) {
    let (rows, nff) = (3usize, 512usize);
    let up_len = rows * nff + up_off;
    let mut g = Graph::new();
    let gate = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = g.input(TensorDesc::new(vec![up_len], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act,
        up_off: up_off as u32,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    let bound = vec![
        (gate, f32_bytes(&rand_f32(rows * nff, seed))),
        (up, f32_bytes(&rand_f32(up_len, seed + 1))),
    ];
    assert_parity(&g, &bound, dst, rows * nff, 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gatedact_silu_parity() {
    gated_test(infr_core::graph::Activation::Silu, 0, 50);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gatedact_gelu_parity() {
    gated_test(infr_core::graph::Activation::Gelu, 0, 52);
}

/// The gates are spread around zero, so both sides of the ReLU run.
#[test]
#[ignore = "requires a Metal GPU"]
fn gatedact_relu_squared_parity() {
    gated_test(infr_core::graph::Activation::ReluSquared, 0, 56);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gatedact_upoff_parity() {
    gated_test(infr_core::graph::Activation::Silu, 128, 54);
}

fn gated_fused_test(act: infr_core::graph::Activation, seed: u64) {
    let (rows, nff) = (3usize, 256usize);
    let mut g = Graph::new();
    let gu = g.input(TensorDesc::new(vec![rows, 2 * nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedActFused {
        gu,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act,
        swiglu_clamp: None,
    });
    let bound = vec![(gu, f32_bytes(&rand_f32(rows * 2 * nff, seed)))];
    assert_parity(&g, &bound, dst, rows * nff, 1e-5);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gatedactfused_parity() {
    gated_fused_test(infr_core::graph::Activation::Silu, 270);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn gatedactfused_relu_squared_parity() {
    gated_fused_test(infr_core::graph::Activation::ReluSquared, 271);
}

/// No clamped squared-ReLU form exists, so a `swiglu_clamp` beside it is refused by name, on the
/// separate and the fused gate/up form.
#[test]
#[ignore = "requires a Metal GPU"]
fn gated_relu_squared_with_a_clamp_is_refused() {
    let be = MetalBackend::new().expect("metal backend");
    let (rows, nff) = (2usize, 32usize);
    let act = infr_core::graph::Activation::ReluSquared;
    let swiglu_clamp = infr_core::graph::swiglu_clamp(1.0);

    let mut separate = Graph::new();
    let gate = separate.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = separate.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let dst = separate.output(TensorDesc::new(vec![rows, nff], DType::F32));
    separate.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp,
    });
    let zeros = f32_bytes(&vec![0.0; rows * nff]);
    refused(
        &be,
        &separate,
        &[(gate, zeros.clone()), (up, zeros.clone())],
        dst,
        "metal Op::GatedAct: swiglu_clamp is defined for",
    );

    let mut fused = Graph::new();
    let gu = fused.input(TensorDesc::new(vec![rows, 2 * nff], DType::F32));
    let dst = fused.output(TensorDesc::new(vec![rows, nff], DType::F32));
    fused.push(Op::GatedActFused {
        gu,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act,
        swiglu_clamp,
    });
    refused(
        &be,
        &fused,
        &[(gu, f32_bytes(&vec![0.0; rows * 2 * nff]))],
        dst,
        "metal Op::GatedActFused: swiglu_clamp is defined for",
    );
}

// ── DeepSeek V4: per-layer SwiGLU clamping + hash-routed MoE ──────────────────────────────
// (docs/models/deepseek-v4.md § "Hash routing and the SwiGLU clamp").
// CPU is the oracle, as everywhere in this suite; the arithmetic itself is pinned against a
// from-definition reference in infr-llama's `seam_op_parity/elementwise.rs` (`swiglu_clamp_*`)
// and `seam_op_parity/moe.rs` (`moe_hash_*`).

/// `Op::GatedAct` / `Op::GatedActFused` with V4's clamp: `act(min(gate, limit)) * clamp(up,
/// ±limit)`. Inputs are scaled past the limit on BOTH sides so the one-sided gate bound and the
/// symmetric `up` bound both bite (an unclamped range would make this a no-op test).
#[test]
#[ignore = "requires a Metal GPU"]
fn gatedact_swiglu_clamp_parity() {
    let (rows, nff) = (3usize, 512usize);
    let limit = 0.5f32;
    let clamp = infr_core::graph::swiglu_clamp(limit);
    let wide =
        |n: usize, seed: u64| -> Vec<f32> { rand_f32(n, seed).iter().map(|v| v * 6.0).collect() };
    let gi = wide(rows * nff, 910);
    let ui = wide(rows * nff, 911);

    let mut g = Graph::new();
    let gate = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let up = g.input(TensorDesc::new(vec![rows, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g.push(Op::GatedAct {
        gate,
        up,
        dst,
        rows: rows as u32,
        nff: nff as u32,
        act: infr_core::graph::Activation::Silu,
        up_off: 0,
        up_stride: 0,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: clamp,
    });
    assert_parity(
        &g,
        &[(gate, f32_bytes(&gi)), (up, f32_bytes(&ui))],
        dst,
        rows * nff,
        1e-5,
    );

    let gu: Vec<f32> = (0..rows)
        .flat_map(|r| {
            gi[r * nff..(r + 1) * nff]
                .iter()
                .chain(&ui[r * nff..(r + 1) * nff])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();
    let mut g2 = Graph::new();
    let gub = g2.input(TensorDesc::new(vec![rows, 2 * nff], DType::F32));
    let dst2 = g2.output(TensorDesc::new(vec![rows, nff], DType::F32));
    g2.push(Op::GatedActFused {
        gu: gub,
        dst: dst2,
        rows: rows as u32,
        nff: nff as u32,
        act: infr_core::graph::Activation::Silu,
        swiglu_clamp: clamp,
    });
    assert_parity(&g2, &[(gub, f32_bytes(&gu))], dst2, rows * nff, 1e-5);
}
