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
fn an_invalid_kda_or_short_decay_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[1, 4]));
    let k = g.input(f32s(&[1, 4]));
    let v = g.input(f32s(&[1, 4]));
    let b = g.input(f32s(&[1, 1]));
    let a = g.input(f32s(&[1, 4]));
    let a_coef = g.weight(f32s(&[1]));
    let dt_bias = g.weight(f32s(&[4]));
    let state = g.input(f32s(&[16]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::Kda {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: 1,
        n_vhead: 3,
        n_khead: 2,
        head_k: 4,
        head_v: 4,
        eps: 1e-6,
        gate_lower_bound: None,
        src_stride: 0,
    });
    says(&refusal(&g), "must be a positive multiple");

    let mut g = Graph::new();
    let q = g.input(f32s(&[1, 4]));
    let k = g.input(f32s(&[1, 4]));
    let v = g.input(f32s(&[1, 4]));
    let b = g.input(f32s(&[1, 1]));
    let a = g.input(f32s(&[1, 4]));
    let a_coef = g.weight(f32s(&[1]));
    let dt_bias = g.weight(f32s(&[1]));
    let state = g.input(f32s(&[16]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::Kda {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: 1,
        n_vhead: 1,
        n_khead: 1,
        head_k: 4,
        head_v: 4,
        eps: 1e-6,
        gate_lower_bound: None,
        src_stride: 0,
    });
    says(&refusal(&g), "dt_bias too small");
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
    says(&got, "plan is not a CpuPlan or GraphPlan");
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
fn a_clamp_on_a_sigmoid_or_squared_relu_gate_is_refused() {
    for (act, fused) in [Activation::Sigmoid, Activation::ReluSquared]
        .into_iter()
        .flat_map(|act| [(act, false), (act, true)])
    {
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
                act,
                swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
            }
        } else {
            Op::GatedAct {
                gate: gu,
                up,
                dst,
                rows: 1,
                nff: 4,
                act,
                up_off: 0,
                up_stride: 4,
                gate_stride: 4,
                gate_block_width: 4,
                swiglu_clamp: Some(infr_core::graph::SwigluClamp::PreAct(1.0)),
            }
        });
        let got = refusal(&g);
        says(&got, "swiglu_clamp is defined for");
        says(&got, &format!("got {act:?}"));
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
fn a_candidate_indexer_with_invalid_geometry_or_block_id_is_refused() {
    let build = |cand_block_size: u32, cand_top_k: u32, with_src: bool, with_dst: bool| {
        let mut g = Graph::new();
        let q = g.input(f32s(&[4]));
        let k_cache = g.input(f32s(&[4, 4]));
        let weights = g.weight(f32s(&[1]));
        let csrc = with_src.then(|| g.input(i32s(&[1])));
        let dst = g.output(i32s(&[2]));
        let cdst = with_dst.then(|| g.output(i32s(&[1])));
        g.push(Op::LightningIndexerCand {
            q,
            k_cache,
            weights,
            dst,
            cand_src: csrc,
            cand_dst: cdst,
            rows: 1,
            kv_len: 4,
            n_head: 1,
            head_dim: 4,
            top_k: 2,
            cand_block_size,
            cand_top_k,
            scale: 1.0,
            pos: 3,
            block_ratio: 1,
        });
        (g, csrc)
    };
    says(&refusal(&build(0, 1, false, true).0), "cand_block_size (0)");
    says(&refusal(&build(2, 0, false, true).0), "cand_top_k (0)");
    says(
        &refusal(&build(2, 1, false, false).0),
        "exactly one of cand_src or cand_dst",
    );
    says(
        &refusal(&build(2, 1, true, true).0),
        "exactly one of cand_src or cand_dst",
    );
    says(
        &refusal(&build(2, 3, false, true).0),
        "exceeds block count 2",
    );

    let (g, csrc) = build(2, 1, true, false);
    let csrc = csrc.unwrap();
    let be = CpuBackend::new();
    let plan = be.compile(&g).unwrap();
    let alloc = |n| be.alloc(n, BufferUsage::Activations).unwrap();
    let (qb, kb, wb, cb, ob) = (alloc(16), alloc(64), alloc(4), alloc(4), alloc(8));
    be.upload(cb.as_ref(), &2u32.to_le_bytes()).unwrap();
    let mut b = Bindings::new();
    b.bind(TensorId(0), qb.as_ref())
        .bind(TensorId(1), kb.as_ref())
        .bind(TensorId(2), wb.as_ref())
        .bind(csrc, cb.as_ref())
        .bind(TensorId(4), ob.as_ref());
    let err = be
        .execute(plan.as_ref(), &b)
        .expect_err("oob block id")
        .to_string();
    says(&err, "past block count 2");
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
            block_ratio: 1,
            pos: 0,
            select_tail: false,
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

    let mut bad_tail = Graph::new();
    let idx = bad_tail.input(i32s(&[1]));
    let dst = bad_tail.output(f32s(&[2]));
    bad_tail.push(Op::TopkMask {
        idx,
        dst,
        rows: 1,
        kv_len: 2,
        top_k: 1,
        block_ratio: 1,
        pos: 0,
        select_tail: true,
    });
    says(&refusal(&bad_tail), "select_tail is only valid");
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
        in_scale: None,
        down_scale: None,
        fused_gate_up: true,
        ungated: false,
        router_ne: 0,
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
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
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
            (*swiglu_clamp, *weight_before) =
                (Some(infr_core::graph::SwigluClamp::PreAct(1.0)), true);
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
    let (g, _) = moe_ffn(|op| {
        if let Op::MoeFfn { ungated, .. } = op {
            *ungated = true;
        }
    });
    says(&refusal(&g), "ungated is incompatible with fused_gate_up");
    let (g, _) = moe_ffn(|op| {
        if let Op::MoeFfn {
            ungated,
            fused_gate_up,
            swiglu_clamp,
            ..
        } = op
        {
            *ungated = true;
            *fused_gate_up = false;
            *swiglu_clamp = Some(infr_core::graph::SwigluClamp::PreAct(1.0));
        }
    });
    says(&refusal(&g), "gated activations only");
}

#[test]
fn mamba2_invalid_shape_or_short_operands_are_refused() {
    let build = |nh: u32, ng: u32, a_len: usize, st_len: usize| {
        let mut g = Graph::new();
        let x = g.input(f32s(&[1, 8]));
        let b = g.input(f32s(&[1, 4]));
        let c = g.input(f32s(&[1, 4]));
        let dt = g.input(f32s(&[1, 4]));
        let a = g.weight(f32s(&[a_len]));
        let d = g.weight(f32s(&[4]));
        let dtb = g.weight(f32s(&[4]));
        let st = g.input(f32s(&[st_len]));
        let dst = g.output(f32s(&[1, 8]));
        g.push(Op::Mamba2 {
            x,
            b,
            c,
            dt,
            a,
            d,
            dt_bias: dtb,
            state: st,
            dst,
            rows: 1,
            n_head: nh,
            head_dim: 2,
            d_state: 4,
            n_group: ng,
        });
        g
    };
    says(&refusal(&build(3, 2, 4, 32)), "invalid shape");
    says(&refusal(&build(4, 1, 2, 32)), "weight lengths");
    says(&refusal(&build(4, 1, 4, 8)), "operand too short");
}

#[test]
fn ungated_latent_moe_ffn_matches_hand_calculation() {
    // 1 row, router width r_ne=6, expert latent width ne=4, n_expert=2, n_used=1, nff=2.
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let rx = g.input(f32s(&[1, 6]));
    let router = g.weight(f32s(&[2, 6]));
    let up = g.weight(f32s(&[2, 2, 4]));
    let down = g.weight(f32s(&[2, 4, 2]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::MoeFfn {
        x,
        router_x: rx,
        router,
        gate_exps: up,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: true,
        router_ne: 6,
        dst,
        ne: 4,
        n_expert: 2,
        n_used: 1,
        n_ff_exp: 2,
        scale: 2.0,
        act: Activation::ReluSquared,
        swiglu_clamp: None,
        gating: MoeGating::Sigmoid,
        norm_w: false,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    });
    let be = CpuBackend::new();
    let upload = |v: &[f32], usage| {
        let buf = be.alloc(v.len() * 4, usage).unwrap();
        be.upload(buf.as_ref(), bytemuck::cast_slice(v)).unwrap();
        buf
    };
    let x_v = [1.0f32, -2.0, 0.5, 0.0];
    let rx_v = [0.5f32, -1.0, 2.0, 0.0, 1.0, 1.0];
    let router_v = [0.0f32; 6]
        .into_iter()
        .chain([0.0, 0.0, 0.5, 0.0, 0.0, 0.0])
        .collect::<Vec<_>>();
    let mut up_v = vec![0.0f32; 2 * 2 * 4];
    up_v[8] = 1.0;
    up_v[12] = -1.0;
    let mut down_v = vec![0.0f32; 2 * 4 * 2];
    down_v[8] = 3.0;
    down_v[9] = 5.0;
    down_v[12] = -2.0;
    down_v[13] = 7.0;
    down_v[14] = 1.0;
    down_v[15] = 1.0;

    let xb = upload(&x_v, BufferUsage::Activations);
    let rxb = upload(&rx_v, BufferUsage::Activations);
    let rb = upload(&router_v, BufferUsage::Weights);
    let ub = upload(&up_v, BufferUsage::Weights);
    let db = upload(&down_v, BufferUsage::Weights);
    let ob = be.alloc(16, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref())
        .bind(rx, rxb.as_ref())
        .bind(router, rb.as_ref())
        .bind(up, ub.as_ref())
        .bind(down, db.as_ref())
        .bind(dst, ob.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap();
    let mut raw = [0u8; 16];
    be.download(ob.as_ref(), &mut raw).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&raw);
    let w = 2.0 * infr_core::math::sigmoid(1.0);
    let want = [3.0 * w, 0.0, -2.0 * w, 1.0 * w];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-6, "got={got:?} want={want:?}");
    }
}

#[test]
fn an_expert_ffn_bound_twice_to_one_buffer_is_refused() {
    let (g, [_, router, gate, down]) = moe_ffn(|_| {});
    for pair in [(gate, router), (down, gate)] {
        let got = refusal_with(&g, &|id| (id == pair.1).then_some(Some(128)), &[pair]);
        says(&got, "are bound to the same owned buffer");
    }
}

/// One owned buffer bound to the router and to a bias is refused. `Op::MoeFfn` reads the biases
/// under the router's lock, so there the second lock would hang, hence the watchdog;
/// `Op::MoeRoute` holds one lock at a time and refuses the same binding.
#[test]
fn a_router_bound_twice_to_one_buffer_is_refused() {
    crate::watchdog::within(|| {
        let mut g = Graph::new();
        let x = g.input(f32s(&[1, 4]));
        let router = g.weight(f32s(&[1, 4]));
        let bias = g.weight(f32s(&[4]));
        let ids = g.output(i32s(&[1]));
        g.push(Op::MoeRoute {
            router_x: x,
            router,
            exp_probs_b: Some(bias),
            router_b: None,
            dst_ids: ids,
            dst_scores: None,
            ne: 4,
            n_expert: 1,
            n_used: 1,
            gating: MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        });
        let refused = |g: &Graph, pair: (TensorId, TensorId)| {
            says(
                &refusal_with(g, &|_| None, &[pair]),
                "are bound to the same owned buffer",
            );
        };
        refused(&g, (bias, router));
        let Op::MoeRoute {
            exp_probs_b,
            router_b,
            ..
        } = &mut g.ops[0]
        else {
            unreachable!("the graph's one op")
        };
        (*exp_probs_b, *router_b) = (None, Some(bias));
        refused(&g, (bias, router));
        for field in 0..4 {
            let (mut g, [_, router, ..]) = moe_ffn(|_| {});
            let bias = g.weight(f32s(&[4]));
            let Op::MoeFfn {
                router_b,
                gate_exps_b,
                up_exps_b,
                down_exps_b,
                ..
            } = &mut g.ops[0]
            else {
                unreachable!("the graph's one op")
            };
            *[router_b, gate_exps_b, up_exps_b, down_exps_b][field] = Some(bias);
            refused(&g, (bias, router));
        }
    })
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
        sinks: None,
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
    // Short `sinks` is refused before any work, and `sinks` aliased to `k_cache` is refused.
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.input(f32s(&[1, 4]));
    let wk_b = g.weight(f32s(&[4, 4]));
    let wv_b = g.weight(f32s(&[4, 4]));
    let sinks = g.weight(f32s(&[1]));
    let dst = g.output(f32s(&[4]));
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 2,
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
        key_bias: None,
        sinks: Some(sinks),
    });
    says(&refusal(&g), "sinks length 1 < n_head 2");
    let got = refusal_with(
        &g,
        &|id| (id == k_cache).then_some(Some(64)),
        &[(sinks, k_cache)],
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

/// An operand the graph declares `Internal` is bound by nobody, and `check_bindings` does not
/// ask for it: the refusal is the arm's, where it reads the buffer. `g` holds one op.
#[track_caller]
fn refused_unbound(g: &Graph, id: TensorId) {
    let got = refusal_with(g, &|t| (t == id).then_some(None), &[]);
    says(
        &got,
        &format!("Internal tensor {} (unlabelled) is not bound", id.0),
    );
}

#[test]
fn an_unbound_weight_read_whole_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let w = g.internal(f32s(&[4]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::RmsNorm {
        x,
        weight: w,
        dst,
        rows: 1,
        dim: 4,
        eps: 1e-6,
    });
    refused_unbound(&g, w);
}

#[test]
fn an_unbound_linear_weight_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let w = g.internal(f32s(&[4, 4]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: 1,
        in_f: 4,
        out_f: 4,
        w_off: 0,
    });
    refused_unbound(&g, w);
}

#[test]
fn an_unbound_gathered_table_is_refused() {
    let mut g = Graph::new();
    let ids = g.input(i32s(&[1]));
    let table = g.internal(f32s(&[4]));
    let dst = g.output(f32s(&[2]));
    g.push(Op::EmbedGather {
        ids,
        table,
        dst,
        rows: 1,
        ne: 2,
        scale: 1.0,
    });
    refused_unbound(&g, table);

    let mut g = Graph::new();
    let ids = g.input(i32s(&[1]));
    let table = g.internal(i32s(&[4]));
    let dst = g.output(i32s(&[2]));
    g.push(Op::GatherI32 {
        ids,
        table,
        dst,
        rows: 1,
        ne: 2,
    });
    refused_unbound(&g, table);
}

#[test]
fn an_unbound_cache_to_write_is_refused() {
    let mut g = Graph::new();
    let src = g.input(f32s(&[4]));
    let cache = g.internal(f32s(&[1, 4]));
    g.push(Op::WriteKv {
        src,
        cache,
        rows: 1,
        row_stride: 4,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    refused_unbound(&g, cache);
}

#[test]
fn an_unbound_attention_operand_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.internal(f32s(&[1, 4]));
    let v_cache = g.internal(f32s(&[1, 4]));
    let comp = g.internal(f32s(&[1, 4]));
    let sinks = g.internal(f32s(&[1]));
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
        sinks: Some(sinks),
        key_bias: None,
        comp: Some(CompSegment {
            cache: comp,
            len: 1,
            ratio: 1,
            bias: None,
        }),
    });
    for id in [k_cache, v_cache, comp, sinks] {
        refused_unbound(&g, id);
    }
}

#[test]
fn an_unbound_mla_cache_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.internal(f32s(&[1, 4]));
    let wk_b = g.weight(f32s(&[4, 4]));
    let wv_b = g.weight(f32s(&[4, 4]));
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
        key_bias: None,
        sinks: None,
    });
    refused_unbound(&g, k_cache);
}

#[test]
fn an_unbound_indexer_cache_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[4]));
    let k_cache = g.internal(f32s(&[2, 4]));
    let weights = g.weight(f32s(&[4]));
    let dst = g.output(i32s(&[1]));
    g.push(Op::LightningIndexer {
        q,
        k_cache,
        weights,
        dst,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        head_dim: 4,
        top_k: 1,
        scale: 1.0,
        pos: 0,
        block_ratio: 1,
    });
    refused_unbound(&g, k_cache);
}

#[test]
fn an_unbound_expert_ffn_operand_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let router = g.internal(f32s(&[1, 4]));
    let gate = g.internal(f32s(&[1, 4, 2]));
    let up = g.internal(f32s(&[1, 4, 2]));
    let down = g.internal(f32s(&[1, 4, 2]));
    let scale = g.internal(f32s(&[1]));
    let bias = g.internal(f32s(&[1]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        in_scale: None,
        down_scale: Some(scale),
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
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
        exp_probs_b: Some(bias),
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    });
    for id in [router, gate, up, down, scale, bias] {
        refused_unbound(&g, id);
    }
}

#[test]
fn an_unbound_router_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 4]));
    let router = g.internal(f32s(&[1, 4]));
    let bias = g.internal(f32s(&[1]));
    let ids = g.output(i32s(&[1]));
    g.push(Op::MoeRoute {
        router_x: x,
        router,
        exp_probs_b: Some(bias),
        router_b: None,
        dst_ids: ids,
        dst_scores: None,
        ne: 4,
        n_expert: 1,
        n_used: 1,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    for id in [router, bias] {
        refused_unbound(&g, id);
    }
}

#[test]
fn a_convolution_of_no_taps_is_refused() {
    for short in [false, true] {
        let mut g = Graph::new();
        let x = g.input(f32s(&[1, 4]));
        let weight = g.weight(f32s(&[4]));
        let state = g.input(f32s(&[4]));
        let dst = g.output(f32s(&[1, 4]));
        g.push(if short {
            Op::ShortConv {
                bcx: x,
                weight,
                state,
                dst,
                rows: 1,
                channels: 4,
                kernel: 0,
            }
        } else {
            Op::Conv1dSilu {
                x,
                weight,
                bias: None,
                state,
                dst,
                rows: 1,
                channels: 4,
                kernel: 0,
            }
        });
        says(&refusal(&g), "a kernel of no taps");
    }
}

#[test]
fn a_hyper_connection_with_short_operands_is_refused() {
    let mut g = Graph::new();
    let mixes = g.input(f32s(&[1]));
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
        n_iter: 1,
    });
    says(&refusal(&g), "too small for rows 1, hc 2");

    let mut g = Graph::new();
    let mixes = g.input(f32s(&[1]));
    let scale = g.weight(f32s(&[2]));
    let base = g.weight(f32s(&[4]));
    let pre = g.output(f32s(&[2]));
    let post = g.output(f32s(&[2]));
    g.push(Op::HyperConnectMixIndep {
        mixes,
        scale,
        base,
        pre,
        post,
        rows: 1,
        hc: 2,
        eps: 1e-6,
        magnitude: 2.0,
    });
    says(&refusal(&g), "too small for rows 1, hc 2");

    let mut g = Graph::new();
    let x = g.input(f32s(&[1]));
    let residual = g.input(f32s(&[8]));
    let post = g.input(f32s(&[2]));
    let dst = g.output(f32s(&[8]));
    g.push(Op::HyperConnectPostIndep {
        x,
        residual,
        post,
        dst,
        rows: 1,
        hc: 2,
        n_embd: 4,
    });
    says(&refusal(&g), "operand buffer too small for 1x2x4");
}

#[test]
fn ssmax_with_short_operands_is_refused() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[2, 4]));
    let s = g.weight(f32s(&[1]));
    let b = g.weight(f32s(&[2]));
    let dst = g.output(f32s(&[2, 4]));
    g.push(Op::Ssmax {
        x,
        s,
        b,
        dst,
        rows: 2,
        n_head: 2,
        head_dim: 2,
        pos: 0,
    });
    says(&refusal(&g), "s/b lengths (1, 2) short of n_head 2");

    let mut g2 = Graph::new();
    let x2 = g2.input(f32s(&[3]));
    let s2 = g2.weight(f32s(&[2]));
    let b2 = g2.weight(f32s(&[2]));
    let dst2 = g2.output(f32s(&[2, 4]));
    g2.push(Op::Ssmax {
        x: x2,
        s: s2,
        b: b2,
        dst: dst2,
        rows: 2,
        n_head: 2,
        head_dim: 2,
        pos: 0,
    });
    says(&refusal(&g2), "x holds 3 elements, short of 8");
}

#[test]
fn msa_indexer_and_attention_refuse_invalid_shapes_and_indices() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[1, 4]));
    let k = g.input(f32s(&[2, 4]));
    let dst = g.output(TensorDesc::new(vec![1, 2], DType::I32));
    g.push(Op::MsaIndexer {
        q,
        k_cache: k,
        dst,
        rows: 1,
        kv_len: 4,
        n_head: 1,
        head_dim: 4,
        block_size: 2,
        top_k: 1,
        local_blocks: 1,
        pos: 3,
    });
    says(&refusal(&g), "indexer cache holds 2 rows but kv_len is 4");

    let mut g2 = Graph::new();
    let q2 = g2.input(f32s(&[1, 4]));
    let k2 = g2.input(f32s(&[4, 4]));
    let v2 = g2.input(f32s(&[4, 4]));
    let bidx2 = g2.input(f32s(&[1]));
    let dst2 = g2.output(f32s(&[1, 4]));
    g2.push(Op::MsaAttention {
        q: q2,
        k_cache: k2,
        v_cache: v2,
        block_idx: bidx2,
        dst: dst2,
        rows: 1,
        kv_len: 4,
        n_head: 1,
        n_kv: 1,
        head_dim: 4,
        scale: 1.0,
        block_size: 2,
        top_k: 2,
        pos: 3,
    });
    says(&refusal(&g2), "block_idx holds 1 elements, need 2");
}

#[test]
fn attn_res_with_short_operands_is_refused() {
    let mut g = Graph::new();
    let bank = g.input(f32s(&[1, 2, 4]));
    let cur = g.input(f32s(&[2, 4]));
    let score_w = g.weight(f32s(&[4]));
    let dst = g.output(f32s(&[2, 4]));
    g.push(Op::AttnRes {
        bank,
        cur,
        score_w,
        dst,
        rows: 2,
        n_ckpt: 2,
        n_embd: 4,
        eps: 1e-5,
    });
    says(&refusal(&g), "operand buffer too small");
}

/// An output buffer of another size than the walk's values is refused before the walk, whether
/// longer than them or, at a narrower declared dtype, as long as the tensor: the KV row an op of
/// this graph writes stays as it was.
#[test]
fn an_output_buffer_of_another_size_is_refused_before_the_walk() {
    for (dtype, bytes) in [(DType::F32, 32), (DType::F16, 8)] {
        let mut g = Graph::new();
        let src = g.input(f32s(&[4]));
        let cache = g.input(f32s(&[1, 4]));
        let dst = g.output(TensorDesc::new(vec![4], dtype));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: 4,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Scale {
            x: src,
            dst,
            s: 1.0,
            n: 4,
        });
        let be = CpuBackend::new();
        let sb = be.alloc(16, BufferUsage::Activations).unwrap();
        be.upload(sb.as_ref(), bytemuck::cast_slice(&[1.0f32; 4]))
            .unwrap();
        let cb = be.alloc(16, BufferUsage::Activations).unwrap();
        let ob = be.alloc(bytes, BufferUsage::Activations).unwrap();
        let mut b = Bindings::new();
        b.bind(src, sb.as_ref())
            .bind(cache, cb.as_ref())
            .bind(dst, ob.as_ref());
        let got = be
            .execute(be.compile(&g).unwrap().as_ref(), &b)
            .expect_err("the walk accepted it")
            .to_string();
        says(&got, &format!("is 16 bytes, and its buffer is {bytes}"));
        let mut row = [7u8; 16];
        be.download(cb.as_ref(), &mut row).unwrap();
        assert_eq!(row, [0; 16], "the walk ran and wrote the cache");
    }
}

/// An f32 input the walk writes back is loaded and copied out as the whole buffer, so a longer one
/// is taken.
#[test]
fn a_longer_input_buffer_is_taken() {
    let (g, x, dst) = add();
    let be = CpuBackend::new();
    let y = TensorId(1);
    let alloc = |n| be.alloc(n, BufferUsage::Activations).unwrap();
    let (xb, yb, ob) = (alloc(256), alloc(16), alloc(16));
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref())
        .bind(y, yb.as_ref())
        .bind(dst, ob.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap();
}

/// The walk's values are f32 whatever dtype an output declares, so an output declared narrower
/// takes a buffer of four bytes an element, and no longer one.
#[test]
fn an_output_declared_f16_takes_its_f32_values() {
    let mut g = Graph::new();
    let x = g.input(f32s(&[4]));
    let dst = g.output(TensorDesc::new(vec![4], DType::F16));
    g.push(Op::Scale {
        x,
        dst,
        s: 1.0,
        n: 4,
    });
    let be = CpuBackend::new();
    let xb = be.alloc(16, BufferUsage::Activations).unwrap();
    let ob = be.alloc(16, BufferUsage::Activations).unwrap();
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref()).bind(dst, ob.as_ref());
    be.execute(be.compile(&g).unwrap().as_ref(), &b).unwrap();
    let got = refusal_with(&g, &|id| (id == dst).then_some(Some(32)), &[]);
    says(&got, "is 16 bytes, and its buffer is 32");
}

#[test]
fn kda_with_invalid_head_counts_or_short_decay_is_refused() {
    let mut g = Graph::new();
    let q = g.input(f32s(&[1, 4]));
    let k = g.input(f32s(&[1, 4]));
    let v = g.input(f32s(&[1, 4]));
    let b = g.input(f32s(&[1, 1]));
    let a = g.input(f32s(&[1, 4]));
    let a_coef = g.weight(f32s(&[1]));
    let dt_bias = g.weight(f32s(&[4]));
    let state = g.input(f32s(&[16]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::Kda {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: 1,
        n_vhead: 3,
        n_khead: 2,
        head_k: 4,
        head_v: 4,
        eps: 1e-6,
        gate_lower_bound: None,
        src_stride: 0,
    });
    says(&refusal(&g), "must be a positive multiple");

    let mut g = Graph::new();
    let q = g.input(f32s(&[1, 4]));
    let k = g.input(f32s(&[1, 4]));
    let v = g.input(f32s(&[1, 4]));
    let b = g.input(f32s(&[1, 1]));
    let a = g.input(f32s(&[1, 4]));
    let a_coef = g.weight(f32s(&[1]));
    let dt_bias = g.weight(f32s(&[1]));
    let state = g.input(f32s(&[16]));
    let dst = g.output(f32s(&[1, 4]));
    g.push(Op::Kda {
        q,
        k,
        v,
        b,
        a,
        a_coef,
        dt_bias,
        state,
        dst,
        rows: 1,
        n_vhead: 1,
        n_khead: 1,
        head_k: 4,
        head_v: 4,
        eps: 1e-6,
        gate_lower_bound: None,
        src_stride: 0,
    });
    says(&refusal(&g), "dt_bias too small");
}

#[test]
fn xielu_matches_ggml_formula_and_refuses_short_input() {
    let cpu = CpuBackend::new();
    let xs = vec![-2.5f32, -0.5, -1e-7, 0.0, 0.25, 1.5, 4.0, -1e-3];
    let (alpha_n, alpha_p, beta, eps) = (0.4f32, -0.3f32, 0.5f32, -1e-5f32);
    let mut g = Graph::new();
    let x = g.input(f32s(&[xs.len()]));
    let dst = g.output(f32s(&[xs.len()]));
    g.push(Op::Xielu {
        x,
        dst,
        n: xs.len() as u32,
        alpha_n,
        alpha_p,
        beta,
        eps,
    });
    let mut got = vec![0.0f32; xs.len()];
    let x_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc x");
    cpu.upload(x_buf.as_ref(), bytemuck::cast_slice(&xs))
        .expect("upload x");
    let dst_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc dst");
    let plan = cpu.compile(&g).expect("compile Op::Xielu");
    let mut b = Bindings::new();
    b.bind(x, x_buf.as_ref());
    b.bind(dst, dst_buf.as_ref());
    cpu.execute(plan.as_ref(), &b).expect("execute Op::Xielu");
    cpu.download(dst_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .expect("download dst");

    let softplus = |v: f64| if v > 20.0 { v } else { v.exp().ln_1p() };
    let alpha_n_eff = beta as f64 + softplus(alpha_n as f64);
    let alpha_p_eff = softplus(alpha_p as f64);
    for (i, &xv) in xs.iter().enumerate() {
        let xf = xv as f64;
        let want = if xf > 0.0 {
            alpha_p_eff * xf * xf + beta as f64 * xf
        } else {
            let clamped = xf.min(eps as f64);
            (clamped.exp_m1() - xf) * alpha_n_eff + beta as f64 * xf
        };
        let err = (got[i] as f64 - want).abs();
        assert!(
            err < 1e-6,
            "xielu[{i}] (x={xv}): got {}, want {want} (err={err})",
            got[i]
        );
    }

    // In-place (`dst == x`) must match out-of-place bit-for-bit.
    let mut g_in = Graph::new();
    let x_in = g_in.input(f32s(&[xs.len()]));
    g_in.push(Op::Xielu {
        x: x_in,
        dst: x_in,
        n: xs.len() as u32,
        alpha_n,
        alpha_p,
        beta,
        eps,
    });
    let x_in_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc x_in");
    cpu.upload(x_in_buf.as_ref(), bytemuck::cast_slice(&xs))
        .expect("upload x_in");
    let plan_in = cpu.compile(&g_in).expect("compile in-place Op::Xielu");
    let mut b_in = Bindings::new();
    b_in.bind(x_in, x_in_buf.as_ref());
    cpu.execute(plan_in.as_ref(), &b_in)
        .expect("execute in-place Op::Xielu");
    let mut got_in = vec![0.0f32; xs.len()];
    cpu.download(x_in_buf.as_ref(), bytemuck::cast_slice_mut(&mut got_in))
        .expect("download x_in");
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_in.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // Short input buffer is refused cleanly.
    let mut g_short = Graph::new();
    let xs_short = g_short.input(f32s(&[2]));
    let dst_short = g_short.output(f32s(&[4]));
    g_short.push(Op::Xielu {
        x: xs_short,
        dst: dst_short,
        n: 4,
        alpha_n,
        alpha_p,
        beta,
        eps,
    });
    says(&refusal(&g_short), "short of 4");
}

#[test]
fn gelu_computes_and_checks_inputs() {
    let cpu = CpuBackend::new();
    let xs = vec![-3.0f32, -1.25, -0.5, 0.0, 0.25, 1.0, 2.5, 5.0];
    let mut g = Graph::new();
    let x = g.input(f32s(&[xs.len()]));
    let dst = g.output(f32s(&[xs.len()]));
    g.push(Op::Gelu {
        x,
        dst,
        n: xs.len() as u32,
    });
    let mut got = vec![0.0f32; xs.len()];
    let x_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc x");
    cpu.upload(x_buf.as_ref(), bytemuck::cast_slice(&xs))
        .expect("upload x");
    let dst_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc dst");
    let plan = cpu.compile(&g).expect("compile Op::Gelu");
    let mut b = Bindings::new();
    b.bind(x, x_buf.as_ref());
    b.bind(dst, dst_buf.as_ref());
    cpu.execute(plan.as_ref(), &b).expect("execute Op::Gelu");
    cpu.download(dst_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .expect("download dst");

    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    for (i, &xv) in xs.iter().enumerate() {
        let xf = xv as f64;
        let want = 0.5 * xf * (1.0 + (k * (xf + 0.044715 * xf * xf * xf)).tanh());
        let err = (got[i] as f64 - want).abs();
        assert!(
            err < 1e-6,
            "gelu[{i}] (x={xv}): got {}, want {want}",
            got[i]
        );
    }

    let mut g_in = Graph::new();
    let x_in = g_in.input(f32s(&[xs.len()]));
    g_in.push(Op::Gelu {
        x: x_in,
        dst: x_in,
        n: xs.len() as u32,
    });
    let x_in_buf = cpu
        .alloc(xs.len() * 4, BufferUsage::Staging)
        .expect("alloc x_in");
    cpu.upload(x_in_buf.as_ref(), bytemuck::cast_slice(&xs))
        .expect("upload x_in");
    let plan_in = cpu.compile(&g_in).expect("compile in-place Op::Gelu");
    let mut b_in = Bindings::new();
    b_in.bind(x_in, x_in_buf.as_ref());
    cpu.execute(plan_in.as_ref(), &b_in)
        .expect("execute in-place Op::Gelu");
    let mut got_in = vec![0.0f32; xs.len()];
    cpu.download(x_in_buf.as_ref(), bytemuck::cast_slice_mut(&mut got_in))
        .expect("download x_in");
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_in.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let mut g_short = Graph::new();
    let xs_short = g_short.input(f32s(&[2]));
    let dst_short = g_short.output(f32s(&[4]));
    g_short.push(Op::Gelu {
        x: xs_short,
        dst: dst_short,
        n: 4,
    });
    says(&refusal(&g_short), "short of 4");
}

#[test]
fn gaussian_topk_match_magnitude_and_altup_predict_validate_and_compute() {
    let cpu = CpuBackend::new();

    // Op::GaussianTopk refuses dim < 2 and non-finite std_mul.
    let mut g_bad_dim = Graph::new();
    let x = g_bad_dim.input(f32s(&[2, 1]));
    let dst = g_bad_dim.output(f32s(&[2, 1]));
    g_bad_dim.push(Op::GaussianTopk {
        x,
        dst,
        rows: 2,
        dim: 1,
        std_mul: 1.6448534,
    });
    says(&refusal(&g_bad_dim), "must be >= 2");

    let mut g_bad_mul = Graph::new();
    let x = g_bad_mul.input(f32s(&[1, 4]));
    let dst = g_bad_mul.output(f32s(&[1, 4]));
    g_bad_mul.push(Op::GaussianTopk {
        x,
        dst,
        rows: 1,
        dim: 4,
        std_mul: f32::NAN,
    });
    says(&refusal(&g_bad_mul), "must be finite");

    // Op::MatchMagnitude refuses dim == 0 and short buffers.
    let mut g_mm_zero = Graph::new();
    let x = g_mm_zero.input(f32s(&[1, 4]));
    let t = g_mm_zero.input(f32s(&[1, 4]));
    let dst = g_mm_zero.output(f32s(&[1, 4]));
    g_mm_zero.push(Op::MatchMagnitude {
        x,
        target: t,
        dst,
        rows: 1,
        dim: 0,
    });
    says(&refusal(&g_mm_zero), "dim must be >= 1");

    // Op::AltupPredict computes exact stream combination and refuses invalid dims.
    let mut g_ap_zero = Graph::new();
    let x = g_ap_zero.input(f32s(&[1, 4]));
    let c = g_ap_zero.input(f32s(&[1, 4]));
    let dst = g_ap_zero.output(f32s(&[1, 4]));
    g_ap_zero.push(Op::AltupPredict {
        x,
        coefs: c,
        dst,
        rows: 1,
        n_altup: 0,
        n_embd: 4,
    });
    says(&refusal(&g_ap_zero), "must be >= 1");

    let mut g = Graph::new();
    let x = g.input(f32s(&[1, 2, 3]));
    let coefs = g.input(f32s(&[1, 4]));
    let dst = g.output(f32s(&[1, 2, 3]));
    g.push(Op::AltupPredict {
        x,
        coefs,
        dst,
        rows: 1,
        n_altup: 2,
        n_embd: 3,
    });
    let xv = [1.0f32, 2.0, -1.0, 0.5, -1.5, 3.0];
    let cv = [0.25f32, -0.5, 1.0, 0.5];
    let xb = cpu.alloc(xv.len() * 4, BufferUsage::Staging).unwrap();
    let cb = cpu.alloc(cv.len() * 4, BufferUsage::Staging).unwrap();
    let db = cpu.alloc(xv.len() * 4, BufferUsage::Staging).unwrap();
    cpu.upload(xb.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
    cpu.upload(cb.as_ref(), bytemuck::cast_slice(&cv)).unwrap();
    let plan = cpu.compile(&g).unwrap();
    let mut b = Bindings::new();
    b.bind(x, xb.as_ref())
        .bind(coefs, cb.as_ref())
        .bind(dst, db.as_ref());
    cpu.execute(plan.as_ref(), &b).unwrap();
    let mut got = vec![0.0f32; 6];
    cpu.download(db.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    // dst[0, d] = x[0, d] * 0.25 + x[1, d] * (-0.5) + x[0, d]
    // dst[1, d] = x[0, d] * 1.0  + x[1, d] * 0.5    + x[1, d]
    let want = [1.0, 3.25, -2.75, 1.75, -0.25, 3.5];
    assert_eq!(got, want);
}
