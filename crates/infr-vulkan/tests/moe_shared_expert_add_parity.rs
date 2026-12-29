#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for the fused `MoeSharedExpertAdd` + residual `Add` epilogue against
//! the separate `moe_shared_expert_add` + `add` dispatches, for gated (qwen35moe) and plain
//! (llama4) combines and both absorbed-Add operand orders.

use std::sync::Arc;

use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_vulkan::VulkanBackend;

fn seeded(n: usize, salt: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.017 + salt).sin() * 0.7 + 0.05)
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn build_graph(rows: usize, n: usize, gate: bool, dst_is_a: bool, unfused: bool) -> Graph {
    let mut g = Graph::new();
    let moe = g.input(TensorDesc::new(vec![rows * n], DType::F32));
    let shexp = g.input(TensorDesc::new(vec![rows * n], DType::F32));
    let gate_id = gate.then(|| g.input(TensorDesc::new(vec![rows], DType::F32)));
    let residual = g.input(TensorDesc::new(vec![rows * n], DType::F32));
    let sub = g.internal(TensorDesc::new(vec![rows * n], DType::F32));
    let out = g.output(TensorDesc::new(vec![rows * n], DType::F32));
    g.push(Op::MoeSharedExpertAdd {
        moe,
        shexp,
        gate: gate_id,
        dst: sub,
        rows: rows as u32,
        n: n as u32,
    });
    let add_in = if unfused {
        let tmp = g.internal(TensorDesc::new(vec![rows * n], DType::F32));
        g.push(Op::Copy {
            src: sub,
            src_off: 0,
            dst: tmp,
            dst_off: 0,
            n: (rows * n) as u32,
        });
        tmp
    } else {
        sub
    };
    let (a, b) = if dst_is_a {
        (add_in, residual)
    } else {
        (residual, add_in)
    };
    g.push(Op::Add {
        a,
        b,
        dst: out,
        n: (rows * n) as u32,
    });
    g
}

fn run(be: &VulkanBackend, g: &Graph) -> Vec<u32> {
    let plan = be.compile(g).unwrap();
    let mut bufs: Vec<(TensorId, Box<dyn infr_core::backend::Buffer>)> = Vec::new();
    for (i, decl) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        let numel = decl.desc.numel();
        match decl.kind {
            TensorKind::Input => {
                let bytes = f32_bytes(&seeded(numel, 0.13 * (i as f32 + 1.0)));
                let b = be
                    .alloc(bytes.len().max(4), BufferUsage::Activations)
                    .unwrap();
                be.upload(b.as_ref(), &bytes).unwrap();
                bufs.push((id, b));
            }
            TensorKind::Output => {
                let b = be.alloc((numel * 4).max(4), BufferUsage::Readback).unwrap();
                bufs.push((id, b));
            }
            _ => {}
        }
    }
    let mut bind = Bindings::new();
    for (id, b) in &bufs {
        bind.bind(*id, b.as_ref());
    }
    be.execute(plan.as_ref(), &bind).unwrap();
    let out = bufs
        .iter()
        .find(|(id, _)| matches!(g.tensors[id.0 as usize].kind, TensorKind::Output))
        .expect("one output")
        .1
        .as_ref();
    let mut bytes = vec![0u8; out.len_bytes()];
    be.download(out, &mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_shared_expert_add_fusion_matches_unfused_path_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(Config::default())))
    else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for rows in [1usize, 4] {
        for n in [64usize, 128] {
            for gate in [true, false] {
                for dst_is_a in [true, false] {
                    let g_fused = build_graph(rows, n, gate, dst_is_a, false);
                    let g_ref = build_graph(rows, n, gate, dst_is_a, true);
                    assert_eq!(
                        run(&be, &g_fused),
                        run(&be, &g_ref),
                        "MoeSharedExpertAdd + Add (rows={rows}, n={n}, gate={gate}, dst_is_a={dst_is_a}) differs from the unfused path"
                    );
                }
            }
        }
    }
}
