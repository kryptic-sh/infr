//! Empty quantized tensors: their buffers have the backend's minimum size, which holds no whole
//! block.

use super::*;

/// Run `g` with every one of `bound` bound to the backend's smallest buffer, what an empty
/// tensor gets: it holds no whole block.
fn run_with_minimum_buffers(g: &Graph, bound: &[TensorId]) {
    let be = MetalBackend::new().expect("metal backend");
    let buffers: Vec<_> = bound
        .iter()
        .map(|_| be.alloc(0, BufferUsage::Activations).unwrap())
        .collect();
    let mut b = Bindings::new();
    for (&id, buffer) in bound.iter().zip(&buffers) {
        b.bind(id, buffer.as_ref());
    }
    be.execute(be.compile(g).unwrap().as_ref(), &b).unwrap();
    be.sync().unwrap();
}

#[test]
#[ignore = "requires a Metal GPU"]
fn an_empty_quantized_input_is_read_as_empty() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![0, 32], DType::Q4_0));
    let dst = g.internal(TensorDesc::new(vec![0], DType::F32));
    g.push(Op::Scale {
        x,
        dst,
        s: 2.0,
        n: 0,
    });
    run_with_minimum_buffers(&g, &[x]);
}

#[test]
#[ignore = "requires a Metal GPU"]
fn an_empty_quantized_weight_is_read_as_empty() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![0, 32], DType::F32));
    let vec = g.weight(TensorDesc::new(vec![0], DType::Q4_0));
    let dst = g.internal(TensorDesc::new(vec![0, 32], DType::F32));
    g.push(Op::MulVec {
        x,
        vec,
        dst,
        rows: 0,
        n: 32,
    });
    run_with_minimum_buffers(&g, &[x, vec]);
}

/// Experts with no feed-forward width have empty banks, which the host path cuts into one stride
/// per expert. Two experts, so that the minimum buffer divided between them is not already zero.
/// The CPU is no reference here, so the output is held to the empty sum.
#[test]
#[ignore = "requires a Metal GPU"]
fn moe_experts_with_empty_quantized_banks_add_nothing() {
    let (ne, n_expert, n_used, nff) = (32usize, 2usize, 1usize, 0usize);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![ne], DType::F32));
    let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
    let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
    let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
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
        (x, f32_bytes(&rand_f32(ne, 100))),
        (router, f32_bytes(&rand_f32(n_expert * ne, 101))),
        (gate, Vec::new()),
        (up, Vec::new()),
        (down, Vec::new()),
    ];
    let be = MetalBackend::new().expect("metal backend");
    assert_eq!(run(&be, &g, &bound, dst, ne), vec![0.0; ne]);
}
