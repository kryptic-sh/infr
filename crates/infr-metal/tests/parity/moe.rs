//! Mixture of experts.

use super::quant_synth::{synth_q4k, synth_q6k};
use super::*;

// F32 experts take the host path.
fn moe_f32_test(act: infr_core::graph::Activation) {
    let (ne, n_expert, n_used, nff) = (64usize, 8usize, 2usize, 128usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(ne, 60))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 61))),
        (gate, f32_bytes(&rand_f32(n_expert * nff * ne, 62))),
        (up, f32_bytes(&rand_f32(n_expert * nff * ne, 63))),
        (down, f32_bytes(&rand_f32(n_expert * ne * nff, 64))),
    ];
    assert_parity(&g, &bound, dst, ne, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_parity() {
    moe_f32_test(infr_core::graph::Activation::Silu);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_relu_squared_parity() {
    moe_f32_test(infr_core::graph::Activation::ReluSquared);
}

// Quantized experts route to the DEVICE MoE path (router GEMV + on-device top-k + expert-table
// GEMVs); the f32 test above keeps the host fallback covered. CPU is the oracle here (its MoE
// matvec dequants the same bytes and dots in f32 — no Q8 activation quantization).
fn moe_quant_test(
    act: infr_core::graph::Activation,
    dtype: DType,
    synth: fn(usize, u32) -> Vec<u8>,
    seed: u32,
) {
    let (ne, n_expert, n_used, nff) = (256usize, 8usize, 3usize, 256usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], dtype));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], dtype));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], dtype));
    let dst = g.output(TensorDesc::new(vec![ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(ne, seed as u64))),
        (router, f32_bytes(&rand_f32(n_expert * ne, seed as u64 + 1))),
        (gate, synth(n_expert * nff * ne, seed + 2)),
        (up, synth(n_expert * nff * ne, seed + 3)),
        (down, synth(n_expert * ne * nff, seed + 4)),
    ];
    // The f32 reference: the production CPU feeds quantized expert banks int8 activations at
    // every row count, the device path does not.
    assert_parity_against(&CpuBackend::reference(), &g, &bound, dst, ne, 1e-3);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_q4k_device_parity() {
    moe_quant_test(
        infr_core::graph::Activation::Silu,
        DType::Q4K,
        synth_q4k,
        80,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_relu_squared_device_parity() {
    let act = infr_core::graph::Activation::ReluSquared;
    moe_quant_test(act, DType::Q4K, synth_q4k, 80);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_q6k_device_parity() {
    moe_quant_test(
        infr_core::graph::Activation::Silu,
        DType::Q6K,
        synth_q6k,
        90,
    );
}

// Softmax gating with a router bias (ERNIE 4.5 MoE's router): the bias is added to the softmax
// PROBABILITY for selection, the weights come from the unbiased probabilities. `x` is one-hot, so
// router row `e` scores `LEAD[e]`: probabilities 0.375 … 0.038, and a +0.45 / +0.40 bias on
// experts 4 and 5 makes the reference select {4, 5}, where both the bias-free router and one that
// added the bias to the logits would select {0, 1}. The CPU run without the bias is asserted to
// differ from the CPU run with it, so a Metal router that drops the bias, or adds it to the
// logits, cannot pass. `dtype` picks the path: F32 experts take the host fallback, Q4_K the
// device path's `moe_topk` kernel (the same data as `moe_softmax_bias_parity` in infr-llama).
fn moe_softmax_bias_test(dtype: DType, synth: fn(usize, u32) -> Vec<u8>, seed: u32) {
    const LEAD: [f32; 8] = [3.0, 2.5, 2.0, 1.5, 1.0, 0.9, 0.8, 0.7];
    const BIAS: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 0.45, 0.40, 0.0, 0.0];
    let (ne, n_expert, n_used, nff) = (256usize, LEAD.len(), 2usize, 256usize);
    let build = |with_bias: bool| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], dtype));
        let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], dtype));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], dtype));
        let bias = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let dst = g.output(TensorDesc::new(vec![ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            down_scale: None,
            fused_gate_up: false,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: infr_core::graph::Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: with_bias.then_some(bias),
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });
        let mut xi = vec![0f32; ne];
        xi[0] = 1.0;
        let ri: Vec<f32> = (0..n_expert * ne)
            .map(|i| if i % ne == 0 { LEAD[i / ne] } else { 0.0 })
            .collect();
        let mut bound = vec![
            (x, f32_bytes(&xi)),
            (router, f32_bytes(&ri)),
            (gate, synth(n_expert * nff * ne, seed)),
            (up, synth(n_expert * nff * ne, seed + 1)),
            (down, synth(n_expert * ne * nff, seed + 2)),
        ];
        if with_bias {
            bound.push((bias, f32_bytes(&BIAS)));
        }
        (g, bound, dst)
    };
    let (g, bound, dst) = build(true);
    let (g0, bound0, dst0) = build(false);
    // The f32 reference, as in `moe_quant_test`: the production CPU's int8 expert activations
    // are not what the device path computes.
    let cpu = run(&CpuBackend::reference(), &g, &bound, dst, ne);
    let cpu0 = run(&CpuBackend::reference(), &g0, &bound0, dst0, ne);
    // In `assert_parity`'s own metric (relative to `max(|cpu|, 1)`): a Metal output equal to the
    // bias-free one must miss the tolerance by a wide factor, not by a rounding.
    const TOL: f32 = 1e-3;
    let moved = cpu
        .iter()
        .zip(&cpu0)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0f32, f32::max);
    assert!(
        moved > 10.0 * TOL,
        "the bias does not change the CPU output ({moved}), so this case cannot tell a router \
         that ignores it"
    );
    assert_parity_against(&CpuBackend::reference(), &g, &bound, dst, ne, TOL);
}

/// F32 experts: the host fallback's router (`sel_probs`-style sort on probabilities plus bias).
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_softmax_bias_host_parity() {
    moe_softmax_bias_test(
        DType::F32,
        |n, seed| f32_bytes(&rand_f32(n, seed as u64)),
        110,
    );
}

/// Q4_K experts: the device path's `moe_topk` kernel ranks probability plus bias.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_softmax_bias_device_parity() {
    moe_softmax_bias_test(DType::Q4K, synth_q4k, 120);
}

// Batched rows through the device MoE path (rows spanning two 256-row chunks): every row routes
// independently; parity vs the CPU reference's per-row loop.
fn moe_batched_rows_test(act: infr_core::graph::Activation) {
    use infr_core::graph::Activation;
    let (rows, ne, n_expert, n_used, nff) = (300usize, 256usize, 8usize, 3usize, 256usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    // x scaled down: the ~50x-real synthetic weights would push gate/up activations past f16
    // range (the kernels' operand precision) with unit-scale inputs — real hidden states don't.
    let xs_small: Vec<f32> = rand_f32(rows * ne, 95).iter().map(|v| v * 0.02).collect();
    let bound = vec![
        (x, f32_bytes(&xs_small)),
        (router, f32_bytes(&rand_f32(n_expert * ne, 96))),
        (gate, synth_q4k(n_expert * nff * ne, 97)),
        (up, synth_q4k(n_expert * nff * ne, 98)),
        (down, synth_q4k(n_expert * ne * nff, 99)),
    ];
    // Reference mirrors the grouped-GEMM path's numerics (same policy as the dense GEMM parity
    // tests): expert weights and stage inputs round to f16 (the kernels' operand precision, f32
    // accumulate), router/top-k stay f32. Residual tolerance covers reassociation over the
    // ~50x-real-magnitude synthetic weights' cancellation tail.
    let r16 =
        |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect() };
    let xs: Vec<f32> = {
        let (_, b) = &bound[0];
        bytemuck::cast_slice::<u8, f32>(b).to_vec()
    };
    let rw: Vec<f32> = {
        let (_, b) = &bound[1];
        bytemuck::cast_slice::<u8, f32>(b).to_vec()
    };
    use infr_gguf::dequant::dequant_block;
    let gw = r16(&dequant_block(DType::Q4K, &bound[2].1).unwrap());
    let uw = r16(&dequant_block(DType::Q4K, &bound[3].1).unwrap());
    let dw = r16(&dequant_block(DType::Q4K, &bound[4].1).unwrap());
    let mut reference = vec![0f32; rows * ne];
    for row in 0..rows {
        let x = &xs[row * ne..(row + 1) * ne];
        let logits: Vec<f32> = (0..n_expert)
            .map(|e| (0..ne).map(|i| rw[e * ne + i] * x[i]).sum::<f32>())
            .collect();
        let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let psum: f32 = probs.iter().sum();
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        idx.truncate(n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e] / psum).sum::<f32>().max(1e-20);
        let x16 = r16(x);
        for &e in &idx {
            let gs = &gw[e * nff * ne..(e + 1) * nff * ne];
            let us = &uw[e * nff * ne..(e + 1) * nff * ne];
            let ds = &dw[e * ne * nff..(e + 1) * ne * nff];
            let gate: Vec<f32> = (0..nff)
                .map(|o| (0..ne).map(|i| gs[o * ne + i] * x16[i]).sum::<f32>())
                .collect();
            let up: Vec<f32> = (0..nff)
                .map(|o| (0..ne).map(|i| us[o * ne + i] * x16[i]).sum::<f32>())
                .collect();
            let act: Vec<f32> = (0..nff)
                .map(|i| {
                    let g = gate[i];
                    let gated = match act {
                        Activation::Silu => g / (1.0 + (-g).exp()),
                        Activation::ReluSquared => g.max(0.0) * g.max(0.0),
                        other => panic!("no reference here for {other:?}"),
                    };
                    gated * up[i]
                })
                .collect();
            let a16 = r16(&act);
            let w_e = (probs[e] / psum) / wsum;
            for o in 0..ne {
                let y: f32 = (0..nff).map(|i| ds[o * nff + i] * a16[i]).sum();
                reference[row * ne + o] += w_e * y;
            }
        }
    }
    let mtl = run(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &bound,
        dst,
        rows * ne,
    );
    assert_close(&reference, &mtl, 5e-3, "moe batched grouped");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_batched_rows_parity() {
    moe_batched_rows_test(infr_core::graph::Activation::Silu);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_batched_rows_relu_squared_parity() {
    moe_batched_rows_test(infr_core::graph::Activation::ReluSquared);
}

/// `Op::MoeFfn` with V4's hash routing (pre-gathered `[rows, n_used]` expert ids) and the routed-
/// expert SwiGLU clamp. f32 expert banks, so this exercises Metal's HOST MoE fallback; the device
/// path's own `moe_topk` hash branch and clamped `gatedact_f32` push are covered by the quantized
/// tests' shapes only once a quantized V4 bank exists.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_hash_routing_parity() {
    let (ne, n_expert, n_used, nff) = (64usize, 8usize, 2usize, 128usize);
    let rows = 2usize;
    // Row 0 → {5, 2}; row 1 → {7, 0}. Disjoint, so a fallback to top-k moves the output.
    let ids: [u32; 4] = [5, 2, 7, 0];
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let eids = g.input(TensorDesc::new(vec![rows, n_used], DType::I32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::Silu,
        // Metal's MoE arm implements softmax gating only (V4's sqrt-softplus is refused there),
        // so this covers the ROUTING and CLAMP changes on the gating Metal does support.
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: infr_core::graph::swiglu_clamp(0.5),
        expert_ids: Some(eids),
        ungated: false,
        router_ne: 0,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 920))),
        (
            eids,
            ids.iter()
                .flat_map(|e| e.to_ne_bytes())
                .collect::<Vec<u8>>(),
        ),
        (router, f32_bytes(&rand_f32(n_expert * ne, 921))),
        (gate, f32_bytes(&rand_f32(n_expert * nff * ne, 922))),
        (up, f32_bytes(&rand_f32(n_expert * nff * ne, 923))),
        (down, f32_bytes(&rand_f32(n_expert * ne * nff, 924))),
    ];
    assert_parity(&g, &bound, dst, rows * ne, 1e-3);
}

/// A clamp beside squared ReLU is refused by `Op::MoeFfn` too, before either path is taken.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_relu_squared_with_a_clamp_is_refused() {
    let (ne, n_expert, nff) = (64usize, 4usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
    let dst = g.output(TensorDesc::new(vec![ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: 2,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::ReluSquared,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: infr_core::graph::swiglu_clamp(1.0),
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });
    let zeros = |n: usize| f32_bytes(&vec![0.0; n]);
    refused(
        &MetalBackend::new().expect("metal backend"),
        &g,
        &[
            (x, zeros(ne)),
            (router, zeros(n_expert * ne)),
            (gate, zeros(n_expert * nff * ne)),
            (up, zeros(n_expert * nff * ne)),
            (down, zeros(n_expert * ne * nff)),
        ],
        dst,
        "metal Op::MoeFfn: swiglu_clamp is defined for",
    );
}
