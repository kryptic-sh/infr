//! Mixture of experts.

use super::linear::f16_row_rounded;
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
        in_scale: None,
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
        in_scale: None,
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
            in_scale: None,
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

/// Reference for the grouped MoE path (`linear_*_cmm_id` + `*_cmm_id_w`): the router and top-k
/// stay f32; each expert's dequantized weights and every stage's activation row round to f16 —
/// after the kernel's power-of-two row scale (`f16_row_rounded`), so a loud row is rounded at
/// its own exponent instead of to infinity — with f32 accumulation, mirroring `MOE_CMM_KERNEL`
/// and `gatedact_f32`. `down_scale` is the per-expert scale the weighted down kernel folds into
/// its scatter.
///
/// Returns the expected output and, per element, the sum of the magnitudes of the down
/// projection's terms, each times its routing weight: what a computed error bound scales with.
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per part of the grouped MoE parity case"
)]
fn grouped_moe_reference(
    act: infr_core::graph::Activation,
    xs: &[f32],
    rw: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    down_scale: Option<&[f32]>,
    (rows, ne, nff, n_expert, n_used): (usize, usize, usize, usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    use infr_core::graph::Activation;
    let r16 =
        |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect() };
    let gw = r16(gate_w);
    let uw = r16(up_w);
    let dw = r16(down_w);
    let mut reference = vec![0f32; rows * ne];
    let mut magnitude = vec![0f32; rows * ne];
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
        let x16 = f16_row_rounded(x, 1, ne);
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
            let act_row: Vec<f32> = (0..nff)
                .map(|i| {
                    let g = gate[i];
                    let gated = match act {
                        Activation::Silu => g / (1.0 + (-g).exp()),
                        Activation::Gelu => infr_core::math::gelu_tanh(g),
                        Activation::ReluSquared => g.max(0.0) * g.max(0.0),
                        other => panic!("no reference here for {other:?}"),
                    };
                    gated * up[i]
                })
                .collect();
            let a16 = f16_row_rounded(&act_row, 1, nff);
            let w_e = (probs[e] / psum) / wsum * down_scale.map_or(1.0, |scales| scales[e]);
            for o in 0..ne {
                let y: f32 = (0..nff).map(|i| ds[o * nff + i] * a16[i]).sum();
                reference[row * ne + o] += w_e * y;
                let terms: f32 = (0..nff).map(|i| (ds[o * nff + i] * a16[i]).abs()).sum();
                magnitude[row * ne + o] += w_e.abs() * terms;
            }
        }
    }
    (reference, magnitude)
}

// Batched rows through the device MoE path (rows spanning two 256-row chunks): every row routes
// independently; parity vs the CPU reference's per-row loop.
fn moe_batched_rows_test(act: infr_core::graph::Activation) {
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
        in_scale: None,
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
    let xs: Vec<f32> = rand_f32(rows * ne, 95).iter().map(|v| v * 0.02).collect();
    let rw = rand_f32(n_expert * ne, 96);
    let (gb, ub, db) = (
        synth_q4k(n_expert * nff * ne, 97),
        synth_q4k(n_expert * nff * ne, 98),
        synth_q4k(n_expert * ne * nff, 99),
    );
    let bound = vec![
        (x, f32_bytes(&xs)),
        (router, f32_bytes(&rw)),
        (gate, gb.clone()),
        (up, ub.clone()),
        (down, db.clone()),
    ];
    // Reference mirrors the grouped-GEMM path's numerics (same policy as the dense GEMM parity
    // tests): expert weights and stage inputs round to f16 (the kernels' operand precision, f32
    // accumulate), router/top-k stay f32. Residual tolerance covers reassociation over the
    // ~50x-real-magnitude synthetic weights' cancellation tail.
    use infr_gguf::dequant::dequant_block;
    let (gw, uw, dw) = (
        dequant_block(DType::Q4K, &gb).unwrap(),
        dequant_block(DType::Q4K, &ub).unwrap(),
        dequant_block(DType::Q4K, &db).unwrap(),
    );
    let (reference, _) = grouped_moe_reference(
        act,
        &xs,
        &rw,
        &gw,
        &uw,
        &dw,
        None,
        (rows, ne, nff, n_expert, n_used),
    );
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
        in_scale: None,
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
        in_scale: None,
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

/// Helper: run `g` on both `CpuBackend::reference()` and `MetalBackend`, assert parity, and
/// assert every kernel in `expect_kerns` was actually dispatched on the Metal GPU (no silent
/// fallback to host).
fn assert_moe_device_parity(
    g: &Graph,
    bound: &[(TensorId, Vec<u8>)],
    dst: TensorId,
    out_n: usize,
    tol: f32,
    expect_kerns: &[&str],
) {
    let cpu = run(&CpuBackend::reference(), g, bound, dst, out_n);
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, g, bound, dst, out_n);
    let names = be.dispatched_kernel_names();
    for &k in expect_kerns {
        assert!(
            names.contains(&k),
            "expected Metal kernel `{k}` to dispatch; saw {names:?}"
        );
    }
    assert_close(&cpu, &mtl, tol, "moe device");
}

/// `gpt-oss` shape on the GPU device path: MXFP4 experts, `fused_gate_up`, `Activation::SwigluOai`,
/// `MoeGating::SoftmaxWeight`, non-256-multiple dims (`ne = 96, nff = 96`), and all four biases
/// (`router_b`, `gate_exps_b`, `up_exps_b`, `down_exps_b`).
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_gpt_oss_mxfp4_biased_swiglu_oai_device_parity() {
    use super::quant_synth::synth_mxfp4;
    let (rows, ne, n_expert, n_used, nff) = (3usize, 96usize, 8usize, 4usize, 96usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate_up = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Mxfp4));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Mxfp4));
    let router_b = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let gate_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
    let up_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
    let down_b = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate_up,
        up_exps: gate_up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::SwigluOai,
        gating: infr_core::graph::MoeGating::SoftmaxWeight,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: Some(router_b),
        gate_exps_b: Some(gate_b),
        up_exps_b: Some(up_b),
        down_exps_b: Some(down_b),
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1001))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1002))),
        (gate_up, synth_mxfp4(n_expert * 2 * nff * ne, 1003)),
        (down, synth_mxfp4(n_expert * ne * nff, 1004)),
        (router_b, f32_bytes(&rand_f32(n_expert, 1005))),
        (gate_b, f32_bytes(&rand_f32(n_expert * nff, 1006))),
        (up_b, f32_bytes(&rand_f32(n_expert * nff, 1007))),
        (down_b, f32_bytes(&rand_f32(n_expert * ne, 1008))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &[
            "add_bias_f32",
            "moe_topk",
            "linear_mxfp4_moe",
            "moe_act_f32",
            "moe_reduce",
        ],
    );
}

/// `Q8_0` experts on the GPU device path with non-256-multiple dims (`ne = 96, nff = 64`).
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_q8_0_device_parity() {
    use super::quant_synth::quantize_q8_0;
    let (rows, ne, n_expert, n_used, nff) = (2usize, 96usize, 6usize, 2usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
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
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1020))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1021))),
        (gate, quantize_q8_0(&rand_f32(n_expert * nff * ne, 1022))),
        (up, quantize_q8_0(&rand_f32(n_expert * nff * ne, 1023))),
        (down, quantize_q8_0(&rand_f32(n_expert * ne * nff, 1024))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &["moe_topk", "linear_q8_0_moe", "moe_act_f32", "moe_reduce"],
    );
}

/// Gemma 4 / DiffusionGemma MoE shape on the GPU device path: `fused_gate_up` + `down_scale`.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_fused_gate_up_down_scale_device_parity() {
    use super::quant_synth::quantize_q8_0;
    let (rows, ne, n_expert, n_used, nff) = (2usize, 64usize, 8usize, 3usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate_up = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let down_scale = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate_up,
        up_exps: gate_up,
        down_exps: down,
        in_scale: None,
        down_scale: Some(down_scale),
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::Gelu,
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
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1030))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1031))),
        (
            gate_up,
            quantize_q8_0(&rand_f32(n_expert * 2 * nff * ne, 1032)),
        ),
        (down, quantize_q8_0(&rand_f32(n_expert * ne * nff, 1033))),
        (down_scale, f32_bytes(&rand_f32(n_expert, 1034))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &["moe_topk", "linear_q8_0_moe", "moe_act_f32", "moe_reduce"],
    );
}

/// `nemotron_h_moe` shape on the GPU device path: `ungated` + `ReluSquared` + `Sigmoid` gating.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_ungated_device_parity() {
    use super::quant_synth::quantize_q8_0;
    let (rows, ne, n_expert, n_used, nff) = (2usize, 64usize, 8usize, 3usize, 96usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: up,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: true,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::ReluSquared,
        gating: infr_core::graph::MoeGating::Sigmoid,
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
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1040))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1041))),
        (up, quantize_q8_0(&rand_f32(n_expert * nff * ne, 1042))),
        (down, quantize_q8_0(&rand_f32(n_expert * ne * nff, 1043))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &["moe_topk", "linear_q8_0_moe", "moe_act_f32", "moe_reduce"],
    );
}

/// `llama4` shape on the GPU device path: `weight_before = true` with `Sigmoid` gating.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_weight_before_device_parity() {
    use super::quant_synth::quantize_q8_0;
    let (rows, ne, n_expert, n_used, nff) = (2usize, 64usize, 8usize, 2usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::Silu,
        gating: infr_core::graph::MoeGating::Sigmoid,
        norm_w: false,
        weight_before: true,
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
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1050))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1051))),
        (gate, quantize_q8_0(&rand_f32(n_expert * nff * ne, 1052))),
        (up, quantize_q8_0(&rand_f32(n_expert * nff * ne, 1053))),
        (down, quantize_q8_0(&rand_f32(n_expert * ne * nff, 1054))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &["moe_topk", "linear_q8_0_moe", "moe_act_f32", "moe_reduce"],
    );
}

/// `n_used > 16` with native `F16`/`BF16` expert banks and odd widths on the GPU device path.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_n_used_over_16_f16_bf16_device_parity() {
    let (rows, ne, n_expert, n_used, nff) = (2usize, 35usize, 24usize, 18usize, 43usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F16));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Bf16));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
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
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(rows * ne, 1060))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1061))),
        (gate, f16_bytes(&rand_f32(n_expert * nff * ne, 1062))),
        (up, bf16_bytes(&rand_f32(n_expert * nff * ne, 1063))),
        (down, f16_bytes(&rand_f32(n_expert * ne * nff, 1064))),
    ];
    assert_moe_device_parity(
        &g,
        &bound,
        dst,
        rows * ne,
        1e-3,
        &[
            "moe_topk",
            "linear_f16_moe",
            "linear_bf16_moe",
            "moe_act_f32",
            "moe_reduce",
        ],
    );
}

/// Host fallback (`F32` experts) with all four biases and `SwigluOai`.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_f32_biases_host_parity() {
    let (ne, n_expert, n_used, nff) = (64usize, 6usize, 2usize, 64usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::F32));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
    let router_b = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let gate_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
    let up_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
    let down_b = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let dst = g.output(TensorDesc::new(vec![ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: infr_core::graph::Activation::SwigluOai,
        gating: infr_core::graph::MoeGating::SoftmaxWeight,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: Some(router_b),
        gate_exps_b: Some(gate_b),
        up_exps_b: Some(up_b),
        down_exps_b: Some(down_b),
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let bound = vec![
        (x, f32_bytes(&rand_f32(ne, 1070))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 1071))),
        (gate, f32_bytes(&rand_f32(n_expert * nff * ne, 1072))),
        (up, f32_bytes(&rand_f32(n_expert * nff * ne, 1073))),
        (down, f32_bytes(&rand_f32(n_expert * ne * nff, 1074))),
        (router_b, f32_bytes(&rand_f32(n_expert, 1075))),
        (gate_b, f32_bytes(&rand_f32(n_expert * nff, 1076))),
        (up_b, f32_bytes(&rand_f32(n_expert * nff, 1077))),
        (down_b, f32_bytes(&rand_f32(n_expert * ne, 1078))),
    ];
    assert_parity(&g, &bound, dst, ne, 1e-3);
}

/// Grouped MoE prefill (`linear_q4k_cmm_id` + `linear_q4k_cmm_id_w`) with loud activation rows
/// (`> 65504.0`): `row_scale_f16` prevents `half` staging overflow on both gate/up and down
/// projections so every output stays finite and matches the reference. The reference mirrors the
/// grouped path's operand rounding (f16 on each stage's row-scaled activations and the dequantized
/// expert weights, f32 accumulate); the bound activation stays the raw loud values.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_large_activations_grouped_cmm_parity() {
    use super::quant_synth::synth_q4k;
    let (rows, ne, n_expert, n_used, nff) = (16usize, 256usize, 4usize, 2usize, 256usize);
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
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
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
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let mut xs = rand_f32(rows * ne, 1090);
    for r in 0..rows {
        if r % 2 == 0 {
            for c in 0..ne {
                xs[r * ne + c] *= 1.0e5;
            }
        }
    }
    // Keep router weights small so softmax(router * x) stays well-conditioned even on 1e5 rows.
    let mut rwf = rand_f32(n_expert * ne, 1091);
    for v in &mut rwf {
        *v *= 1.0e-5;
    }
    let (gb, ub, db) = (
        synth_q4k(n_expert * nff * ne, 1092),
        synth_q4k(n_expert * nff * ne, 1093),
        synth_q4k(n_expert * ne * nff, 1094),
    );
    let bound = vec![
        (x, f32_bytes(&xs)),
        (router, f32_bytes(&rwf)),
        (gate, gb.clone()),
        (up, ub.clone()),
        (down, db.clone()),
    ];
    use infr_gguf::dequant::dequant_block;
    let (gw, uw, dw) = (
        dequant_block(DType::Q4K, &gb).unwrap(),
        dequant_block(DType::Q4K, &ub).unwrap(),
        dequant_block(DType::Q4K, &db).unwrap(),
    );
    let (reference, _) = grouped_moe_reference(
        infr_core::graph::Activation::Silu,
        &xs,
        &rwf,
        &gw,
        &uw,
        &dw,
        None,
        (rows, ne, nff, n_expert, n_used),
    );
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, rows * ne);
    let names = be.dispatched_kernel_names();
    for &k in &["row_scale_f16", "linear_q4k_cmm_id", "linear_q4k_cmm_id_w"] {
        assert!(
            names.contains(&k),
            "expected Metal kernel `{k}` to dispatch; saw {names:?}"
        );
    }
    for (i, (&r, &mm)) in reference.iter().zip(mtl.iter()).enumerate() {
        assert!(
            mm.is_finite(),
            "moe elem {i}: non-finite metal={mm} ref={r}"
        );
        let err = (r - mm).abs() / r.abs().max(1.0);
        assert!(err <= 5e-3, "moe elem {i}: ref={r} metal={mm} err={err}");
    }
}

/// Grouped MoE prefill (`*_cmm_id` + `*_cmm_id_w`) with `fused_gate_up = true` and
/// `down_scale = Some(...)` across `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `Q5_K`, and `Q4_0`
/// (including mixed bank dtypes and non-256-multiple `nff` on 32-block down banks).
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_ffn_fused_gate_up_down_scale_grouped_cmm_parity() {
    use super::quant_synth::{quantize_q4_0, quantize_q8_0, synth_q5_0, synth_q5k};

    let make_bank = |dt: DType, n_elem: usize, seed: u32| -> Vec<u8> {
        match dt {
            DType::Q4K => synth_q4k(n_elem, seed),
            DType::Q6K => synth_q6k(n_elem, seed),
            DType::Q5K => synth_q5k(n_elem, seed),
            DType::Q8_0 => quantize_q8_0(&rand_f32(n_elem, seed as u64)),
            DType::Q5_0 => synth_q5_0(n_elem, seed),
            DType::Q4_0 => quantize_q4_0(&rand_f32(n_elem, seed as u64)),
            other => panic!("unexpected dtype {other:?}"),
        }
    };

    let cases = [
        (
            DType::Q4K,
            DType::Q6K,
            256usize,
            256usize,
            "linear_q4k_cmm_id",
            "linear_q6k_cmm_id_w",
            1100u32,
        ),
        (
            DType::Q5K,
            DType::Q8_0,
            256,
            128,
            "linear_q5k_cmm_id",
            "linear_q8_0_cmm_id_w",
            1110,
        ),
        (
            DType::Q5_0,
            DType::Q4_0,
            128,
            128,
            "linear_q5_0_cmm_id",
            "linear_q4_0_cmm_id_w",
            1120,
        ),
    ];

    let (rows, n_expert, n_used) = (20usize, 6usize, 2usize);
    let ds_vals = [-1.5f32, 0.25, 2.0, -0.75, 1.25, 0.5];

    for (gdt, ddt, ne, nff, gate_kern, down_kern, seed) in cases {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gate_up = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], gdt));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], ddt));
        let down_scale = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate_up,
            up_exps: gate_up,
            down_exps: down,
            in_scale: None,
            down_scale: Some(down_scale),
            fused_gate_up: true,
            ungated: false,
            router_ne: 0,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: infr_core::graph::Activation::Gelu,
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
        });
        let xs: Vec<f32> = rand_f32(rows * ne, seed as u64)
            .into_iter()
            .map(|v| v * 0.05)
            .collect();
        let router_w = rand_f32(n_expert * ne, seed as u64 + 1);
        let gate_b = make_bank(gdt, n_expert * 2 * nff * ne, seed + 2);
        let down_b = make_bank(ddt, n_expert * ne * nff, seed + 3);
        let bound = vec![
            (x, f32_bytes(&xs)),
            (router, f32_bytes(&router_w)),
            (gate_up, gate_b.clone()),
            (down, down_b.clone()),
            (down_scale, f32_bytes(&ds_vals)),
        ];
        // The grouped `*_cmm_id` path rounds each stage's operands to f16 after the row scale
        // (`row_scale_f16` + the half-fragment MMA tiles), so the expected values come from the
        // f16-rounded reference, not the pure-f32 CPU backend.
        use infr_gguf::dequant::dequant_block;
        let gu = dequant_block(gdt, &gate_b).unwrap();
        let mut gw = Vec::with_capacity(n_expert * nff * ne);
        let mut uw = Vec::with_capacity(n_expert * nff * ne);
        for e in 0..n_expert {
            let base = e * 2 * nff * ne;
            gw.extend_from_slice(&gu[base..base + nff * ne]);
            uw.extend_from_slice(&gu[base + nff * ne..base + 2 * nff * ne]);
        }
        let dw = dequant_block(ddt, &down_b).unwrap();
        let (reference, _) = grouped_moe_reference(
            infr_core::graph::Activation::Gelu,
            &xs,
            &router_w,
            &gw,
            &uw,
            &dw,
            Some(&ds_vals[..]),
            (rows, ne, nff, n_expert, n_used),
        );
        let be = MetalBackend::new().expect("metal backend");
        be.observe_dispatches(true);
        let mtl = run(&be, &g, &bound, dst, rows * ne);
        let names = be.dispatched_kernel_names();
        for &k in &["row_scale_f16", "gatedact_f32", gate_kern, down_kern] {
            assert!(
                names.contains(&k),
                "expected Metal kernel `{k}` to dispatch; saw {names:?}"
            );
        }
        assert_close(&reference, &mtl, 5e-3, "moe device");
    }
}

/// Grouped MoE with `nff = 704` over a full 256-row chunk and a skewed router: expert 0 takes
/// every row (eight token tiles), expert 2 takes 33 (a full tile and a one-row tile), expert 3
/// exactly one, experts 4 and 5 none. The router reads only the first three columns of `x`, a
/// one-hot row class whose amplitude varies by row, so the routing weights differ between the
/// rows of one expert.
fn skewed_grouped_moe_test(ddt: DType, down_b: Vec<u8>, down_kern: &str) {
    let (rows, ne, n_expert, n_used, nff) = (256usize, 256usize, 6usize, 2usize, 704usize);
    // The two experts each row class selects, and their router scores. Class 1 scores expert 0
    // lower than its other expert, so expert 0 is not always in slot 0.
    const ROUTES: [[(usize, f32); 2]; 3] = [
        [(0, 2.0), (1, 1.0)],
        [(0, 1.0), (2, 2.0)],
        [(0, 2.0), (3, 1.0)],
    ];
    let class = |row: usize| match row {
        77 => 2,
        _ if row == 0 || row % 8 == 3 => 1,
        _ => 0,
    };
    let mut rw = vec![0f32; n_expert * ne];
    for (c, route) in ROUTES.iter().enumerate() {
        for e in 0..n_expert {
            rw[e * ne + c] = -2.0;
        }
        for &(e, score) in route {
            rw[e * ne + c] = score;
        }
    }
    let mut xs: Vec<f32> = rand_f32(rows * ne, 1200).iter().map(|v| v * 0.05).collect();
    for row in 0..rows {
        let x = &mut xs[row * ne..(row + 1) * ne];
        x[..ROUTES.len()].fill(0.0);
        x[class(row)] = 0.5 + (row % 7) as f32 * 0.25;
    }
    // The rows each expert gets, from the logits the router will compute.
    let mut counts = vec![0usize; n_expert];
    for x in xs.chunks(ne) {
        let logits: Vec<f32> = rw
            .chunks(ne)
            .map(|w| w.iter().zip(x).map(|(w, x)| w * x).sum())
            .collect();
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        for &e in &order[..n_used] {
            counts[e] += 1;
        }
    }
    assert_eq!(counts, [256, 222, 33, 1, 0, 0]);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], ddt));
    let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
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
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let (gate_b, up_b) = (
        synth_q4k(n_expert * nff * ne, 1201),
        synth_q4k(n_expert * nff * ne, 1202),
    );
    use infr_gguf::dequant::dequant_block;
    let (gw, uw, dw) = (
        dequant_block(DType::Q4K, &gate_b).unwrap(),
        dequant_block(DType::Q4K, &up_b).unwrap(),
        dequant_block(ddt, &down_b).unwrap(),
    );
    let bound = vec![
        (x, f32_bytes(&xs)),
        (router, f32_bytes(&rw)),
        (gate, gate_b),
        (up, up_b),
        (down, down_b),
    ];
    let (reference, magnitude) = grouped_moe_reference(
        infr_core::graph::Activation::Silu,
        &xs,
        &rw,
        &gw,
        &uw,
        &dw,
        None,
        (rows, ne, nff, n_expert, n_used),
    );
    let be = MetalBackend::new().expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, rows * ne);
    let names = be.dispatched_kernel_names();
    for k in [
        "moe_map",
        "row_scale_f16",
        "linear_q4k_cmm_id",
        "gatedact_f32",
        down_kern,
    ] {
        assert!(
            names.contains(&k),
            "expected Metal kernel `{k}` to dispatch; saw {names:?}"
        );
    }
    // The kernels and the reference both round each activation to f16, but from f32 sums taken
    // in different orders, so a value next to a rounding boundary may land one f16 step apart:
    // at most 2^-10 of itself for a normal f16. A gate or up sum that nearly cancels, or an f16
    // subnormal, can be off by a larger share of its own value, but such a term is tiny beside
    // the summed magnitude, so 2^-10 of that magnitude still bounds the output, the down
    // projection's f32 accumulation included. The decoded weights are exact in f32 on both sides.
    let step = 2f32.powi(-10);
    for (i, ((&r, &m), &mag)) in reference.iter().zip(&mtl).zip(&magnitude).enumerate() {
        let bound = step * mag;
        assert!(
            (r - m).abs() <= bound,
            "moe elem {i} (row {}): ref={r} metal={m} bound={bound}",
            i / ne
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn a_skewed_grouped_moe_with_q5_0_down_matches_the_f16_reference() {
    use super::quant_synth::synth_q5_0;
    let down = synth_q5_0(6 * 256 * 704, 1203);
    skewed_grouped_moe_test(DType::Q5_0, down, "linear_q5_0_cmm_id_w");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn a_skewed_grouped_moe_with_q8_0_down_matches_the_f16_reference() {
    use super::quant_synth::quantize_q8_0;
    let down = quantize_q8_0(&rand_f32(6 * 256 * 704, 1204));
    skewed_grouped_moe_test(DType::Q8_0, down, "linear_q8_0_cmm_id_w");
}

/// `Op::MoeRoute` matches the CPU reference for both `dst_ids` and `dst_scores` across all four
/// `MoeGating` modes, optional `router_b`, optional `exp_probs_b`, and group-limited `-inf`
/// masking.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_route_matches_cpu_across_gating_bias_and_groups() {
    use infr_core::graph::MoeGating;

    let (rows, ne, n_expert, n_used) = (4usize, 64usize, 16usize, 4usize);
    let cases = [
        (MoeGating::Softmax, false, false, 0u32, 0u32, true, 1200u64),
        (MoeGating::Softmax, true, true, 4, 2, true, 1201),
        (MoeGating::Sigmoid, true, true, 4, 2, true, 1202),
        (MoeGating::SqrtSoftplus, false, true, 4, 2, true, 1203),
        (MoeGating::SoftmaxWeight, true, false, 0, 0, true, 1204),
        (MoeGating::Softmax, false, true, 4, 2, false, 1205),
    ];
    let cpu_be = CpuBackend::reference();
    let mtl_be = MetalBackend::new().expect("metal backend");

    for (gating, has_rb, has_epb, ng, ng_used, want_scores, seed) in cases {
        let mut g = Graph::new();
        let rx = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let router_b = has_rb.then(|| g.weight(TensorDesc::new(vec![n_expert], DType::F32)));
        let exp_probs_b = has_epb.then(|| g.weight(TensorDesc::new(vec![n_expert], DType::F32)));
        let dst_ids = g.output(TensorDesc::new(vec![rows, n_used], DType::F32));
        let dst_scores =
            want_scores.then(|| g.output(TensorDesc::new(vec![rows, n_expert], DType::F32)));
        g.push(Op::MoeRoute {
            router_x: rx,
            router,
            exp_probs_b,
            router_b,
            dst_ids,
            dst_scores,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            gating,
            n_expert_groups: ng,
            n_expert_groups_used: ng_used,
        });
        let mut bound = vec![
            (rx, f32_bytes(&rand_f32(rows * ne, seed))),
            (router, f32_bytes(&rand_f32(n_expert * ne, seed + 10))),
        ];
        if let Some(rb) = router_b {
            bound.push((rb, f32_bytes(&rand_f32(n_expert, seed + 20))));
        }
        if let Some(epb) = exp_probs_b {
            let b: Vec<f32> = rand_f32(n_expert, seed + 30)
                .into_iter()
                .map(|v| v * 0.25)
                .collect();
            bound.push((epb, f32_bytes(&b)));
        }
        let mut reads = vec![(dst_ids, rows * n_used)];
        if let Some(ds) = dst_scores {
            reads.push((ds, rows * n_expert));
        }

        let cpu = run_multi(&cpu_be, &g, &bound, &reads);
        mtl_be.observe_dispatches(true);
        let mtl = run_multi(&mtl_be, &g, &bound, &reads);
        let names = mtl_be.dispatched_kernel_names();
        assert!(
            names.contains(&"moe_route"),
            "expected `moe_route` kernel to dispatch; saw {names:?}"
        );

        let cpu_ids: Vec<u32> = cpu[0].iter().map(|v| v.to_bits()).collect();
        let mtl_ids: Vec<u32> = mtl[0].iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            cpu_ids, mtl_ids,
            "MoeRoute ids mismatch for {gating:?} rb={has_rb} epb={has_epb} groups={ng}/{ng_used}"
        );
        if want_scores {
            let mut saw_neg_inf = false;
            for (i, (&c, &m)) in cpu[1].iter().zip(mtl[1].iter()).enumerate() {
                if c == f32::NEG_INFINITY {
                    assert_eq!(
                        m,
                        f32::NEG_INFINITY,
                        "MoeRoute score[{i}] must mask dropped group to -inf for {gating:?}"
                    );
                    saw_neg_inf = true;
                } else {
                    let err = (c - m).abs() / c.abs().max(1.0);
                    assert!(
                        err <= 1e-4,
                        "MoeRoute score[{i}] {gating:?}: cpu={c} metal={m} err={err}"
                    );
                }
            }
            if ng > 1 && ng_used > 0 && ng_used < ng {
                assert!(saw_neg_inf, "expected dropped groups to emit -inf scores");
            }
        }
    }
}

/// Invalid `Op::MoeRoute` / `Op::MoeFfn` routing configs return clean errors instead of panicking.
#[test]
#[ignore = "requires a Metal GPU"]
fn invalid_moe_route_and_ffn_shapes_return_clean_errors() {
    let be = MetalBackend::new().expect("metal backend");
    let mut g = Graph::new();
    let rx = g.input(TensorDesc::new(vec![1, 32], DType::F32));
    let router = g.weight(TensorDesc::new(vec![8, 32], DType::F32));
    let dst_ids = g.output(TensorDesc::new(vec![1, 9], DType::F32));
    g.push(Op::MoeRoute {
        router_x: rx,
        router,
        exp_probs_b: None,
        router_b: None,
        dst_ids,
        dst_scores: None,
        ne: 32,
        n_expert: 8,
        n_used: 9,
        gating: infr_core::graph::MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    let bound = vec![
        (rx, f32_bytes(&rand_f32(32, 1300))),
        (router, f32_bytes(&rand_f32(8 * 32, 1301))),
    ];
    refused(&be, &g, &bound, dst_ids, "exceeds n_expert");
}
