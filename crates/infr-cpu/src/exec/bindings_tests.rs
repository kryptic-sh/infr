//! What `execute`, `upload` and `download` make of a caller's graph and buffers, case by case: a
//! refusal here is an `Error` whose text names what is wrong.

use crate::*;
use infr_core::graph::{CompSegment, MoeGating};
use infr_core::tensor::TensorDesc;
use std::any::Any;

fn f32s(shape: &[usize]) -> TensorDesc {
    TensorDesc::new(shape.to_vec(), DType::F32)
}

fn i32s(shape: &[usize]) -> TensorDesc {
    TensorDesc::new(shape.to_vec(), DType::I32)
}

/// Another backend's buffer.
struct Foreign;

impl Buffer for Foreign {
    fn len_bytes(&self) -> usize {
        1 << 20
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Runs `g` with a zeroed buffer of its own size for every tensor, but for what `bind` says of a
/// tensor: `Some(None)` leaves it unbound, `Some(Some(n))` gives it `n` bytes. `alias` binds its
/// first tensor to its second's buffer. The error `execute` returns.
fn refusal_with(
    g: &Graph,
    bind: &dyn Fn(TensorId) -> Option<Option<usize>>,
    alias: &[(TensorId, TensorId)],
) -> String {
    let be = CpuBackend::new();
    let ids: Vec<TensorId> = (0..g.tensors.len() as u32).map(TensorId).collect();
    let bufs: Vec<Option<Box<dyn Buffer>>> = ids
        .iter()
        .map(|&id| {
            let whole = g.desc(id).numel() * 4;
            bind(id)
                .unwrap_or(Some(whole))
                .map(|n| be.alloc(n, BufferUsage::Activations).unwrap())
        })
        .collect();
    let mut b = Bindings::new();
    for &id in &ids {
        let from = alias.iter().find(|a| a.0 == id).map_or(id, |a| a.1);
        if let Some(buf) = &bufs[from.0 as usize] {
            b.bind(id, buf.as_ref());
        }
    }
    let plan = be.compile(g).unwrap();
    be.execute(plan.as_ref(), &b)
        .expect_err("the walk accepted it")
        .to_string()
}

fn refusal(g: &Graph) -> String {
    refusal_with(g, &|_| None, &[])
}

#[track_caller]
fn says(got: &str, want: &str) {
    assert!(got.contains(want), "wanted `{want}` in: {got}");
}

/// `dst = x + y`, four elements.
fn add() -> (Graph, TensorId, TensorId) {
    let mut g = Graph::new();
    let x = g.input(f32s(&[4]));
    let y = g.input(f32s(&[4]));
    let dst = g.output(f32s(&[4]));
    g.push(Op::Add {
        a: x,
        b: y,
        dst,
        n: 4,
    });
    (g, x, dst)
}

#[test]
fn an_unbound_input_is_refused() {
    let (g, x, _) = add();
    let got = refusal_with(&g, &|id| (id == x).then_some(None), &[]);
    says(&got, "Input tensor 0 (unlabelled) is not bound");
}

#[test]
fn an_unbound_weight_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let w = g.weight(f32s(&[4]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: 1,
        dim: 4,
        eps: 1e-6,
    });
    let got = refusal_with(&g, &|id| (id == w).then_some(None), &[]);
    says(&got, "Weight tensor 1 (unlabelled) is not bound");
}

#[test]
fn another_backends_buffer_is_refused() {
    let (g, x, _) = add();
    let be = CpuBackend::new();
    let other = Foreign;
    let mut b = Bindings::new();
    b.bind(x, &other);
    let got = be
        .execute(be.compile(&g).unwrap().as_ref(), &b)
        .expect_err("a foreign buffer")
        .to_string();
    says(&got, "another backend's buffer");
}

#[test]
fn a_short_input_is_refused() {
    let (g, x, _) = add();
    let got = refusal_with(&g, &|id| (id == x).then_some(Some(8)), &[]);
    says(&got, "holds 16 bytes, and its buffer 8");
}

#[test]
fn an_output_buffer_of_another_size_is_refused() {
    let (g, _, dst) = add();
    let got = refusal_with(&g, &|id| (id == dst).then_some(Some(32)), &[]);
    says(&got, "is 16 bytes, and its buffer is 32");
}

#[test]
fn another_backends_plan_is_refused() {
    struct Other;
    impl Plan for Other {
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    let got = CpuBackend::new()
        .execute(&Other, &Bindings::new())
        .expect_err("a foreign plan")
        .to_string();
    says(&got, "plan is not a GraphPlan");
}

#[test]
fn a_copy_past_either_end_of_a_buffer_is_refused() {
    let be = CpuBackend::new();
    let buf = be.alloc(8, BufferUsage::Activations).unwrap();
    let text = |r: Result<()>| r.expect_err("the copy was taken").to_string();
    says(
        &text(be.upload(buf.as_ref(), &[0; 12])),
        "the source is longer than the destination",
    );
    says(
        &text(be.download(buf.as_ref(), &mut [0; 12])),
        "the destination is longer than the source",
    );
    says(
        &text(be.upload(&Foreign, &[0; 4])),
        "not a writable CPU buffer",
    );
    says(
        &text(be.download(&Foreign, &mut [0; 4])),
        "the source is not a CPU buffer",
    );
}

#[test]
fn a_clamp_on_a_sigmoid_gate_is_refused() {
    for fused in [false, true] {
        let mut g = Graph::new();
        let gu = g.input(f32s(&[1, 4]));
        let up = g.input(f32s(&[1, 4]));
        let dst = g.output(f32s(&[1, 4]));
        g.push(if fused {
            Op::GatedActFused {
                gu,
                dst,
                rows: 1,
                nff: 2,
                act: Activation::Sigmoid,
                swiglu_clamp: Some(1.0),
            }
        } else {
            Op::GatedAct {
                gate: gu,
                up,
                dst,
                rows: 1,
                nff: 4,
                act: Activation::Sigmoid,
                up_off: 0,
                up_stride: 4,
                gate_stride: 4,
                gate_block_width: 4,
                swiglu_clamp: Some(1.0),
            }
        });
        says(&refusal(&g), "swiglu_clamp is defined for");
    }
}

#[test]
fn a_gathered_table_that_is_not_i32_is_refused() {
    let mut g = Graph::new();
    let ids = g.input(i32s(&[1]));
    let table = g.weight(f32s(&[4]));
    let dst = g.output(i32s(&[2]));
    g.push(Op::GatherI32 {
        ids,
        table,
        dst,
        rows: 1,
        ne: 2,
    });
    says(&refusal(&g), "the table must be an I32 tensor");
}

#[test]
fn gather_rows_with_the_wrong_dtype_is_refused() {
    let mut g = Graph::new();
    let src = g.input(f32s(&[4]));
    let idx = g.input(f32s(&[1]));
    let dst = g.output(f32s(&[4]));
    g.push(Op::GatherRows {
        src,
        idx,
        dst,
        rows: 1,
        idx_off: 0,
        src_stride: 4,
        src_col: 0,
        n: 4,
        group: 1,
        dst_group_stride: 1,
        dst_row_off: 0,
        fill: 0.0,
    });
    says(&refusal(&g), "idx must be I32");
}

#[test]
fn an_indexer_over_impossible_sizes_is_refused() {
    let with = |block_ratio: u32, kv_len: u32, top_k: u32| {
        let mut g = Graph::new();
        let q = g.input(f32s(&[4]));
        let k_cache = g.input(f32s(&[2, 4]));
        let weights = g.weight(f32s(&[4]));
        let dst = g.output(i32s(&[4]));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows: 1,
            kv_len,
            n_head: 1,
            head_dim: 4,
            top_k,
            scale: 1.0,
            pos: 0,
            block_ratio,
        });
        refusal(&g)
    };
    says(&with(0, 2, 1), "block_ratio 0");
    says(&with(1, 0, 1), "an indexer over no keys");
    says(&with(1, 2, 3), "exceeds kv_len 2");
    says(&with(1, 4, 1), "indexer cache holds 2 rows but kv_len is 4");
}

#[test]
fn a_top_k_mask_over_nothing_or_past_its_keys_is_refused() {
    let with = |kv_len: u32, index: u32| {
        let mut g = Graph::new();
        let idx = g.input(i32s(&[1]));
        let dst = g.output(f32s(&[2]));
        g.push(Op::TopkMask {
            idx,
            dst,
            rows: 1,
            kv_len,
            top_k: 1,
        });
        let be = CpuBackend::new();
        let ib = be.alloc(4, BufferUsage::Activations).unwrap();
        be.upload(ib.as_ref(), &index.to_le_bytes()).unwrap();
        let ob = be.alloc(8, BufferUsage::Activations).unwrap();
        let mut b = Bindings::new();
        b.bind(idx, ib.as_ref()).bind(dst, ob.as_ref());
        be.execute(be.compile(&g).unwrap().as_ref(), &b)
            .expect_err("the mask was made")
            .to_string()
    };
    says(&with(0, 0), "a mask over no keys");
    // An I32 input reaches the op as its value widened to f32, whose bits are what it reads.
    says(&with(2, 1), "is past kv_len 2");
}

#[test]
fn a_compress_pool_over_impossible_sizes_is_refused() {
    let with = |window: u32, blocks: u32| {
        let mut g = Graph::new();
        let values = g.input(f32s(&[4]));
        let scores = g.input(f32s(&[4]));
        let dst = g.output(f32s(&[4]));
        g.push(Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd: 4,
        });
        refusal(&g)
    };
    says(&with(0, 1), "a block pools at least one row");
    says(&with(1, 2), "too small for blocks 2");
}

/// One `Op::MoeFfn` of one expert: `change` edits the op before it is pushed.
fn moe_ffn(change: impl FnOnce(&mut Op)) -> (Graph, [TensorId; 4]) {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let router = g.weight(f32s(&[1, 4]));
    let gate = g.weight(f32s(&[1, 4, 4]));
    let down = g.weight(f32s(&[1, 4, 2]));
    let dst = g.output(f32s(&[1, 4]));
    let mut op = Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: gate,
        down_exps: down,
        down_scale: None,
        fused_gate_up: true,
        dst,
        ne: 4,
        n_expert: 1,
        n_used: 1,
        n_ff_exp: 2,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    };
    change(&mut op);
    g.push(op);
    (g, [x, router, gate, down])
}

#[test]
fn an_expert_ffn_that_means_nothing_is_refused() {
    let (g, _) = moe_ffn(|op| {
        if let Op::MoeFfn {
            swiglu_clamp,
            weight_before,
            ..
        } = op
        {
            (*swiglu_clamp, *weight_before) = (Some(1.0), true);
        }
    });
    says(&refusal(&g), "output-side weighting only");
    let (g, _) = moe_ffn(|op| {
        if let Op::MoeFfn {
            expert_ids,
            x,
            n_expert_groups,
            ..
        } = op
        {
            (*expert_ids, *n_expert_groups) = (Some(*x), 2);
        }
    });
    says(&refusal(&g), "hash routing");
}

#[test]
fn an_expert_ffn_bound_twice_to_one_buffer_is_refused() {
    let (g, [_, router, gate, down]) = moe_ffn(|_| {});
    for pair in [(gate, router), (down, gate)] {
        let got = refusal_with(&g, &|id| (id == pair.1).then_some(Some(128)), &[pair]);
        says(&got, "are bound to the same owned buffer");
    }
}

#[test]
fn a_router_bound_twice_to_one_buffer_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let router = g.weight(f32s(&[1, 4]));
    let bias = g.weight(f32s(&[4]));
    let ids = g.output(i32s(&[1]));
    g.push(Op::MoeRoute {
        router_x: x,
        router,
        exp_probs_b: Some(bias),
        dst_ids: ids,
        dst_scores: None,
        ne: 4,
        n_expert: 1,
        n_used: 1,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    says(
        &refusal_with(&g, &|_| None, &[(bias, router)]),
        "are bound to the same owned buffer",
    );
}

/// One `Op::Mla` over one row, with a `key_bias` of `bias` elements.
fn mla(bias: usize) -> (Graph, TensorId, TensorId) {
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.input(f32s(&[1, 4]));
    let wk_b = g.weight(f32s(&[4, 4]));
    let wv_b = g.weight(f32s(&[4, 4]));
    let key_bias = g.weight(f32s(&[bias]));
    let dst = g.output(f32s(&[4]));
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        q_head_dim: 4,
        kv_lora_rank: 2,
        qk_nope_dim: 2,
        qk_rope_dim: 2,
        v_head_dim: 4,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        theta: 1e4,
        freq_factors: None,
        key_bias: Some(key_bias),
    });
    (g, k_cache, wk_b)
}

#[test]
fn an_mla_that_means_nothing_is_refused() {
    let (g, ..) = mla(3);
    says(&refusal(&g), "Op::Mla key_bias");
    let (g, k_cache, wk_b) = mla(1);
    let got = refusal_with(
        &g,
        &|id| (id == k_cache).then_some(Some(64)),
        &[(wk_b, k_cache)],
    );
    says(&got, "are bound to the same owned buffer");
}

#[test]
fn an_attention_that_means_nothing_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.input(f32s(&[1, 4]));
    let v_cache = g.input(f32s(&[1, 4]));
    let comp = g.input(f32s(&[1, 4]));
    let dst = g.output(f32s(&[4]));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 4,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: Some(CompSegment {
            cache: comp,
            len: 1,
            ratio: 0,
            bias: None,
        }),
    });
    says(&refusal(&g), "ratio 0");
}

#[test]
fn a_hyper_connection_of_no_iterations_is_refused() {
    let mut g = Graph::new();
    let mixes = g.input(f32s(&[4]));
    let scale = g.weight(f32s(&[3]));
    let base = g.weight(f32s(&[4]));
    let pre = g.output(f32s(&[4]));
    g.push(Op::HyperConnectMix {
        mixes,
        scale,
        base,
        pre,
        gates: None,
        rows: 1,
        hc: 2,
        eps: 1e-6,
        n_iter: 0,
    });
    says(&refusal(&g), "Sinkhorn runs at least one");
}
