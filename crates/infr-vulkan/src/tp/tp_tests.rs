use super::*;

/// A device-free stand-in for a per-rank inner buffer. TP needs >= 2 physical GPUs, so the real
/// path can never run in CI; the byte accounting these tests pin is pure, so it is exercised
/// over stubs instead.
struct StubBuf(usize);

impl Buffer for StubBuf {
    fn len_bytes(&self) -> usize {
        self.0
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        None
    }
}

fn bufs(lens: &[usize]) -> Vec<Box<dyn Buffer>> {
    lens.iter()
        .map(|&n| Box::new(StubBuf(n)) as Box<dyn Buffer>)
        .collect()
}

#[test]
fn len_bytes_is_the_logical_size_replica_is_one_buf_shards_sum() {
    // A replica: every rank holds the WHOLE tensor, so the logical size is one buffer's size —
    // NOT 4 * 1024. Summing a replica would report W× the tensor.
    let rep = TpBuffer {
        kind: TpKind::Replica,
        bufs: bufs(&[1024, 1024, 1024, 1024]),
    };
    assert_eq!(rep.len_bytes(), 1024);

    // A KV shard: each rank holds its heads' slice, so the logical size is the SUM. Reporting
    // bufs[0] here is the bug — the caller then re-shards an already-sharded size.
    let kv = TpBuffer {
        kind: TpKind::Kv,
        bufs: bufs(&[256, 256, 256, 256]),
    };
    assert_eq!(kv.len_bytes(), 1024);

    // Same for a sliced weight, whichever device role it carries.
    for role in [TpRole::Column, TpRole::Row] {
        let wt = TpBuffer {
            kind: TpKind::Weight(role),
            bufs: bufs(&[300, 300]),
        };
        assert_eq!(wt.len_bytes(), 600);
    }
}

#[test]
fn sharded_len_bytes_sums_rather_than_multiplying_rank_zero() {
    // Sum, not `bufs[0] * W`: a ragged split must report what the ranks actually hold.
    let kv = TpBuffer {
        kind: TpKind::Kv,
        bufs: bufs(&[100, 200, 300]),
    };
    assert_eq!(kv.len_bytes(), 600);
}

#[test]
fn shard_bytes_divides_and_rejects_an_unaligned_quantized_kv_size() {
    assert_eq!(shard_kv_bytes(4096, 2).expect("divisible"), 2048);
    assert_eq!(shard_kv_bytes(4096, 4).expect("divisible"), 1024);
    assert_eq!(shard_kv_bytes(0, 4).expect("zero is divisible"), 0);
    assert_eq!(shard_kv_bytes(777, 1).expect("world 1 divides all"), 777);

    // Not divisible ⇒ error, never a truncating divide. The message must keep naming the case
    // that reaches it, since the fix is a KV-format change and not anything about the model.
    let e = shard_kv_bytes(4098, 4).expect_err("4098 is not a multiple of 4");
    let msg = e.to_string();
    assert!(msg.contains("4098"), "{msg}");
    assert!(msg.contains("quantized KV padding"), "{msg}");
}

#[test]
fn kv_alloc_copy_round_trip_reshards_exactly_once() {
    // THE invariant that makes the bug impossible to reintroduce, and the one
    // `SeamKv::mtp_snapshot_delta` got wrong: it reads `len_bytes()` off a KV buffer and hands
    // it straight back to `alloc(KvCache)` / `copy_buffer`, both of which shard. Feeding a
    // sharded buffer's logical size back through the shard must land on the per-rank size
    // again — not on `full/W²`.
    for w in [1usize, 2, 4, 8] {
        let per = 512usize;
        let kv = TpBuffer {
            kind: TpKind::Kv,
            bufs: bufs(&vec![per; w]),
        };
        assert_eq!(kv.len_bytes(), per * w);
        assert_eq!(shard_kv_bytes(kv.len_bytes(), w).expect("divisible"), per);
    }
}

/// A graph with no row-parallel projection has nothing to all-reduce: every op is replicated,
/// and it runs as one segment. It used to fail building a zero-byte all-reduce transport.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn tp_runs_a_graph_without_a_row_parallel_projection() {
    let tp =
        TensorParallelBackend::new(vec![VulkanBackend::new().expect("vulkan")], 1, 1, 1, false)
            .expect("1-rank TP world");
    let n = 64usize;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![n], DType::F32));
    let y = g.output(TensorDesc::new(vec![n], DType::F32));
    g.push(Op::Add {
        a: x,
        b: x,
        dst: y,
        n: n as u32,
    });
    let xs: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let xb = tp.alloc(n * 4, BufferUsage::Activations).unwrap();
    tp.upload(xb.as_ref(), bytemuck::cast_slice(&xs)).unwrap();
    let yb = tp.alloc(n * 4, BufferUsage::Activations).unwrap();
    let plan = tp.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(x, xb.as_ref());
    bind.bind(y, yb.as_ref());
    tp.execute(plan.as_ref(), &bind)
        .expect("a replicated-only graph runs under TP");
    let mut got = vec![0f32; n];
    tp.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    let want: Vec<f32> = xs.iter().map(|v| v + v).collect();
    assert_eq!(got, want);
}

#[test]
fn trailing_row_parallel_linear_keeps_its_all_reduce_and_output_kind() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let w_col = g.weight(TensorDesc::new(vec![16, 8], DType::F32));
    let w_row = g.weight(TensorDesc::new(vec![8, 16], DType::F32));
    let h = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, 8], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w_col,
        dst: h,
        m: 1,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: h,
        weight: w_row,
        dst: y,
        m: 1,
        in_f: 16,
        out_f: 8,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_col {
            TpRole::Column
        } else if tid == w_row {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let lowered = lower_tp_graph(&g, 2, role, |_| false).expect("lowers cleanly");
    assert_eq!(
        lowered.segments,
        vec![(2, Some(y))],
        "trailing row-parallel Linear must still record its all-reduce boundary"
    );
    assert!(
        lowered.promoted_boundary.is_empty(),
        "Output boundary must stay caller-bound rather than shadowed by an internal buffer"
    );
    assert_eq!(
        lowered.lowered.tensors[y.0 as usize].kind,
        TensorKind::Output
    );
    assert_eq!(lowered.reduce_spec, Some((8 * 4, DType::F32)));
}

#[test]
fn op_add_rejects_sharded_operands() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let w_col = g.weight(TensorDesc::new(vec![16, 8], DType::F32));
    let h = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, 16], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w_col,
        dst: h,
        m: 1,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::Add {
        a: h,
        b: h,
        dst: y,
        n: 16,
    });

    let err = lower_tp_graph(
        &g,
        2,
        |tid| {
            if tid == w_col {
                TpRole::Column
            } else {
                TpRole::Replicated
            }
        },
        |_| false,
    )
    .err()
    .expect("Op::Add on sharded tensors must fail");
    assert!(
        err.to_string().contains("sharded"),
        "unexpected error: {err}"
    );
}

#[test]
fn mismatched_boundary_dtypes_are_rejected_deterministically() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let w_col = g.weight(TensorDesc::new(vec![16, 8], DType::F32));
    let w_row = g.weight(TensorDesc::new(vec![8, 16], DType::F32));
    let h1 = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    let b1 = g.internal(TensorDesc::new(vec![1, 8], DType::F32)); // 32 bytes, F32
    let h2 = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    let b2 = g.output(TensorDesc::new(vec![1, 16], DType::F16)); // 32 bytes, F16 (same byte size!)
    g.push(Op::Linear {
        x,
        weight: w_col,
        dst: h1,
        m: 1,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: h1,
        weight: w_row,
        dst: b1,
        m: 1,
        in_f: 16,
        out_f: 8,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: b1,
        weight: w_col,
        dst: h2,
        m: 1,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: h2,
        weight: w_row,
        dst: b2,
        m: 1,
        in_f: 16,
        out_f: 8,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_col {
            TpRole::Column
        } else if tid == w_row {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let err = lower_tp_graph(&g, 2, role, |_| false)
        .err()
        .expect("mixed F32/F16 boundaries must fail even with identical byte sizes");
    assert!(
        err.to_string().contains("differ in dtype"),
        "unexpected error: {err}"
    );
}

#[test]
fn attn_temp_lowers_cleanly_for_replicated_and_sharded_inputs() {
    // Replicated input: `n` is unchanged and `dst` stays replicated (accepted by `Op::Add`).
    let mut g_rep = Graph::new();
    let x_rep = g_rep.input(TensorDesc::new(vec![2, 8], DType::F32));
    let h_rep = g_rep.internal(TensorDesc::new(vec![2, 8], DType::F32));
    let y_rep = g_rep.output(TensorDesc::new(vec![2, 8], DType::F32));
    g_rep.push(Op::AttnTemp {
        x: x_rep,
        dst: h_rep,
        rows: 2,
        n: 8,
        pos: 64,
        floor_scale: 32,
        scale: 0.1,
        offset: 0,
    });
    g_rep.push(Op::Add {
        a: x_rep,
        b: h_rep,
        dst: y_rep,
        n: 16,
    });

    let lowered_rep = lower_tp_graph(&g_rep, 2, |_| TpRole::Replicated, |_| false)
        .expect("replicated AttnTemp lowers cleanly");
    match &lowered_rep.lowered.ops[0] {
        Op::AttnTemp { n, rows, .. } => {
            assert_eq!(*rows, 2);
            assert_eq!(*n, 8, "replicated AttnTemp must keep full row width");
        }
        other => panic!("expected Op::AttnTemp, got {other:?}"),
    }
    assert_eq!(lowered_rep.lowered.desc(h_rep).numel(), 16);
    assert!(lowered_rep.reduce_spec.is_none());

    // Sharded input: both in-place and out-of-place `Op::AttnTemp` divide `n` by world `w`,
    // shrink sharded scratch decls to `numel / w`, and preserve `Shard::Sharded` into the
    // following row-parallel projection.
    let mut g_sharded = Graph::new();
    let x = g_sharded.input(TensorDesc::new(vec![2, 8], DType::F32));
    let w_col = g_sharded.weight(TensorDesc::new(vec![16, 8], DType::F32));
    let w_row = g_sharded.weight(TensorDesc::new(vec![8, 16], DType::F32));
    let q = g_sharded.internal(TensorDesc::new(vec![2, 16], DType::F32));
    let q_scaled = g_sharded.internal(TensorDesc::new(vec![2, 16], DType::F32));
    let y = g_sharded.output(TensorDesc::new(vec![2, 8], DType::F32));
    g_sharded.push(Op::Linear {
        x,
        weight: w_col,
        dst: q,
        m: 2,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g_sharded.push(Op::AttnTemp {
        x: q,
        dst: q,
        rows: 2,
        n: 16,
        pos: 64,
        floor_scale: 32,
        scale: 0.1,
        offset: 0,
    });
    g_sharded.push(Op::AttnTemp {
        x: q,
        dst: q_scaled,
        rows: 2,
        n: 16,
        pos: 64,
        floor_scale: 32,
        scale: 0.1,
        offset: 0,
    });
    g_sharded.push(Op::Linear {
        x: q_scaled,
        weight: w_row,
        dst: y,
        m: 2,
        in_f: 16,
        out_f: 8,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_col {
            TpRole::Column
        } else if tid == w_row {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let lowered_sharded =
        lower_tp_graph(&g_sharded, 2, role, |_| false).expect("sharded AttnTemp lowers cleanly");
    for idx in [1usize, 2] {
        match &lowered_sharded.lowered.ops[idx] {
            Op::AttnTemp { n, rows, .. } => {
                assert_eq!(*rows, 2);
                assert_eq!(*n, 8, "sharded AttnTemp op {idx} must halve row width");
            }
            other => panic!("expected Op::AttnTemp at {idx}, got {other:?}"),
        }
    }
    assert_eq!(lowered_sharded.lowered.desc(q).numel(), 16);
    assert_eq!(lowered_sharded.lowered.desc(q_scaled).numel(), 16);
    assert_eq!(lowered_sharded.segments, vec![(4, Some(y))]);
    assert_eq!(lowered_sharded.reduce_spec, Some((16 * 4, DType::F32)));
}

#[test]
fn attn_temp_rejects_sharded_width_not_divisible_by_world() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let w_col = g.weight(TensorDesc::new(vec![16, 8], DType::F32));
    let q = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w_col,
        dst: q,
        m: 1,
        in_f: 8,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::AttnTemp {
        x: q,
        dst: q,
        rows: 1,
        n: 15,
        pos: 64,
        floor_scale: 32,
        scale: 0.1,
        offset: 0,
    });

    let err = lower_tp_graph(
        &g,
        2,
        |tid| {
            if tid == w_col {
                TpRole::Column
            } else {
                TpRole::Replicated
            }
        },
        |_| false,
    )
    .err()
    .expect("sharded AttnTemp with n=15 must fail for world=2");
    let msg = err.to_string();
    assert!(msg.contains("AttnTemp n=15"), "unexpected error: {msg}");
    assert!(
        msg.contains("not divisible by world 2"),
        "unexpected error: {msg}"
    );
}

#[test]
fn tp_lowering_accepts_embed_gather_penalties_argmax_and_sample() {
    let ne = 8usize;
    let vocab = 16usize;
    let mut g = Graph::new();
    let tok_ids = g.input(TensorDesc::new(vec![1], DType::I32));
    let w_embd = g.weight(TensorDesc::new(vec![vocab, ne], DType::Q8_0));
    let hidden = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
    let w_col = g.weight(TensorDesc::new(vec![16, ne], DType::F32));
    let w_row = g.weight(TensorDesc::new(vec![ne, 16], DType::F32));
    let w_lm = g.weight(TensorDesc::new(vec![vocab, ne], DType::F32));
    let h = g.internal(TensorDesc::new(vec![1, 16], DType::F32));
    let sub = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
    let logits = g.output(TensorDesc::new(vec![1, vocab], DType::F32));
    let hist = g.input(TensorDesc::new(vec![8], DType::U32));
    let state = g.input(TensorDesc::new(vec![vocab], DType::U32));
    let u_in = g.input(TensorDesc::new(vec![1], DType::F32));
    let argmax_id = g.output(TensorDesc::new(vec![1], DType::F32));
    let sample_id = g.output(TensorDesc::new(vec![1], DType::F32));

    // Segment 0: EmbedGather -> col Linear -> row Linear (cut after op 2)
    g.push(Op::EmbedGather {
        ids: tok_ids,
        table: w_embd,
        dst: hidden,
        rows: 1,
        ne: ne as u32,
        scale: 1.0,
    });
    g.push(Op::Linear {
        x: hidden,
        weight: w_col,
        dst: h,
        m: 1,
        in_f: ne as u32,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::Linear {
        x: h,
        weight: w_row,
        dst: sub,
        m: 1,
        in_f: 16,
        out_f: ne as u32,
        w_off: 0,
    });
    // Segment 1: residual Add reads cross-cut `hidden` + `sub` -> LM head -> Penalties -> Argmax + Sample
    g.push(Op::Add {
        a: hidden,
        b: sub,
        dst: hidden,
        n: ne as u32,
    });
    g.push(Op::Linear {
        x: hidden,
        weight: w_lm,
        dst: logits,
        m: 1,
        in_f: ne as u32,
        out_f: vocab as u32,
        w_off: 0,
    });
    g.push(Op::Penalties {
        x: logits,
        hist,
        state,
        n: vocab as u32,
        prompt_len: 1,
        seed_len: 1,
        last_n: 8,
        repeat: 1.1,
        presence: 0.0,
        frequency: 0.0,
        pos: 0,
    });
    g.push(Op::Argmax {
        x: logits,
        dst: argmax_id,
        n: vocab as u32,
        rows: 1,
    });
    g.push(Op::Sample {
        x: logits,
        u: u_in,
        dst: sample_id,
        n: vocab as u32,
        top_k: 4,
        temp: 0.8,
        top_p: 0.9,
        min_p: 0.05,
    });

    let role = |tid| {
        if tid == w_col {
            TpRole::Column
        } else if tid == w_row {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let lowered = lower_tp_graph(&g, 2, role, |_| false)
        .expect("TP lowering must accept EmbedGather, Penalties, Argmax, and Sample");
    assert_eq!(lowered.segments, vec![(3, Some(sub)), (8, None)]);
    // Both `sub` (all-reduced boundary) and `hidden` (cross-cut replicated scratch) are promoted
    // to Input so persistent per-rank buffers carry them across the cut.
    assert_eq!(
        lowered.lowered.tensors[hidden.0 as usize].kind,
        TensorKind::Input
    );
    assert_eq!(
        lowered.lowered.tensors[sub.0 as usize].kind,
        TensorKind::Input
    );
    assert!(lowered.promoted_boundary.contains(&hidden));
    assert!(lowered.promoted_boundary.contains(&sub));
    // Only `sub` is all-reduced.
    assert_eq!(lowered.reduce_spec, Some((ne * 4, DType::F32)));
}

#[test]
fn fused_qkv_prefill_lowers_linear_copystrided_attention_and_row_o_for_world_2() {
    use infr_core::graph::AttnMask;

    let batch = 2usize;
    let ne = 16usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let head_dim = 4usize;
    let qrow = n_head * head_dim; // 16
    let kvrow = n_kv * head_dim; // 8
    let stride = qrow + 2 * kvrow; // 32
    let ctx = 8usize;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![batch, ne], DType::F32));
    let pos = g.input(TensorDesc::new(vec![batch], DType::I32));
    let w_qkv = g.weight(TensorDesc::new(vec![stride, ne], DType::F32));
    let w_o = g.weight(TensorDesc::new(vec![ne, qrow], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![ctx, kvrow], DType::F16));
    let v_cache = g.input(TensorDesc::new(vec![ctx, kvrow], DType::F16));

    let qkvbuf = g.internal(TensorDesc::new(vec![batch, stride], DType::F32));
    let q = g.internal(TensorDesc::new(vec![batch, qrow], DType::F32));
    let k = g.internal(TensorDesc::new(vec![batch, kvrow], DType::F32));
    let v = g.internal(TensorDesc::new(vec![batch, kvrow], DType::F32));
    let q16 = g.internal(TensorDesc::new(vec![batch, qrow], DType::F16));
    let k16 = g.internal(TensorDesc::new(vec![batch, kvrow], DType::F16));
    let attn_out = g.internal(TensorDesc::new(vec![batch, qrow], DType::F32));
    let y = g.output(TensorDesc::new(vec![batch, ne], DType::F32));

    // 0: fused QKV Linear
    g.push(Op::Linear {
        x,
        weight: w_qkv,
        dst: qkvbuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: stride as u32,
        w_off: 0,
    });
    // 1..=3: CopyStrided extracting q, k, v from qkvbuf
    for (dst, off, n) in [
        (q, 0u32, qrow as u32),
        (k, qrow as u32, kvrow as u32),
        (v, (qrow + kvrow) as u32, kvrow as u32),
    ] {
        g.push(Op::CopyStrided {
            src: qkvbuf,
            src_off: off,
            src_stride: stride as u32,
            dst,
            dst_off: 0,
            dst_stride: n,
            rows: batch as u32,
            n,
        });
    }
    // 4..=5: Rope on Q and K
    g.push(Op::Rope {
        x: q,
        positions: pos,
        freq_factors: None,
        dst: q16,
        rows: batch as u32,
        n_head: n_head as u32,
        head_dim: head_dim as u32,
        rope_dim: head_dim as u32,
        theta: 10000.0,
        neox: false,
        backward: false,
        x_off: 0,
        x_stride: 0,
        bias: None,
    });
    g.push(Op::Rope {
        x: k,
        positions: pos,
        freq_factors: None,
        dst: k16,
        rows: batch as u32,
        n_head: n_kv as u32,
        head_dim: head_dim as u32,
        rope_dim: head_dim as u32,
        theta: 10000.0,
        neox: false,
        backward: false,
        x_off: 0,
        x_stride: 0,
        bias: None,
    });
    // 6..=7: WriteKv
    g.push(Op::WriteKv {
        src: k16,
        cache: k_cache,
        rows: batch as u32,
        row_stride: kvrow as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: v,
        cache: v_cache,
        rows: batch as u32,
        row_stride: kvrow as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    // 8: Attention
    g.push(Op::Attention {
        q: q16,
        k_cache,
        v_cache,
        dst: attn_out,
        rows: batch as u32,
        kv_len: batch as u32,
        n_head: n_head as u32,
        n_kv: n_kv as u32,
        head_dim: head_dim as u32,
        scale: 0.5,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    // 9: Row-parallel O projection
    g.push(Op::Linear {
        x: attn_out,
        weight: w_o,
        dst: y,
        m: batch as u32,
        in_f: qrow as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_qkv {
            TpRole::Column
        } else if tid == w_o {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let is_kv = |tid| tid == k_cache || tid == v_cache;
    let lowered = lower_tp_graph(&g, 2, role, is_kv).expect("fused QKV prefill lowers cleanly");

    // Verify fused QKV Linear out_f halved: 32 -> 16
    match &lowered.lowered.ops[0] {
        Op::Linear {
            in_f, out_f, w_off, ..
        } => {
            assert_eq!(*in_f, ne as u32);
            assert_eq!(*out_f, (stride / 2) as u32);
            assert_eq!(*w_off, 0);
        }
        other => panic!("expected Linear at 0, got {other:?}"),
    }
    // Verify CopyStrided extracts for q, k, v halved
    let expected_copies = [
        (
            0u32,
            (stride / 2) as u32,
            0u32,
            (qrow / 2) as u32,
            (qrow / 2) as u32,
        ),
        (
            (qrow / 2) as u32,
            (stride / 2) as u32,
            0u32,
            (kvrow / 2) as u32,
            (kvrow / 2) as u32,
        ),
        (
            ((qrow + kvrow) / 2) as u32,
            (stride / 2) as u32,
            0u32,
            (kvrow / 2) as u32,
            (kvrow / 2) as u32,
        ),
    ];
    for (idx, &(want_src_off, want_src_stride, want_dst_off, want_dst_stride, want_n)) in
        expected_copies.iter().enumerate()
    {
        match &lowered.lowered.ops[1 + idx] {
            Op::CopyStrided {
                src_off,
                src_stride,
                dst_off,
                dst_stride,
                rows,
                n,
                ..
            } => {
                assert_eq!(*src_off, want_src_off, "copy {idx} src_off");
                assert_eq!(*src_stride, want_src_stride, "copy {idx} src_stride");
                assert_eq!(*dst_off, want_dst_off, "copy {idx} dst_off");
                assert_eq!(*dst_stride, want_dst_stride, "copy {idx} dst_stride");
                assert_eq!(*rows, batch as u32, "copy {idx} rows must stay full batch");
                assert_eq!(*n, want_n, "copy {idx} n");
            }
            other => panic!("expected CopyStrided at {}, got {other:?}", 1 + idx),
        }
    }
    // Verify Attention heads halved and row-parallel O in_f halved
    match &lowered.lowered.ops[8] {
        Op::Attention {
            n_head: nh,
            n_kv: nk,
            ..
        } => {
            assert_eq!(*nh, (n_head / 2) as u32);
            assert_eq!(*nk, (n_kv / 2) as u32);
        }
        other => panic!("expected Attention at 8, got {other:?}"),
    }
    match &lowered.lowered.ops[9] {
        Op::Linear { in_f, out_f, .. } => {
            assert_eq!(*in_f, (qrow / 2) as u32);
            assert_eq!(*out_f, ne as u32);
        }
        other => panic!("expected Linear at 9, got {other:?}"),
    }
    // Verify resized scratch + KV decls and all-reduce boundary
    assert_eq!(lowered.lowered.desc(qkvbuf).numel(), batch * stride / 2);
    assert_eq!(lowered.lowered.desc(q).numel(), batch * qrow / 2);
    assert_eq!(lowered.lowered.desc(k).numel(), batch * kvrow / 2);
    assert_eq!(lowered.lowered.desc(v).numel(), batch * kvrow / 2);
    assert_eq!(lowered.segments, vec![(10, Some(y))]);
    assert_eq!(lowered.reduce_spec, Some((batch * ne * 4, DType::F32)));
}

#[test]
fn fused_qkv_decode_scales_column_linear_w_off_and_refuses_misaligned_offsets() {
    let ne = 16usize;
    let qrow = 16usize;
    let kvrow = 8usize;
    let stride = qrow + 2 * kvrow;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let w_qkv = g.weight(TensorDesc::new(vec![stride, ne], DType::F32));
    let w_o = g.weight(TensorDesc::new(vec![ne, qrow], DType::F32));
    let q = g.internal(TensorDesc::new(vec![1, qrow], DType::F32));
    let k = g.internal(TensorDesc::new(vec![1, kvrow], DType::F32));
    let v = g.internal(TensorDesc::new(vec![1, kvrow], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, ne], DType::F32));

    g.push(Op::Linear {
        x,
        weight: w_qkv,
        dst: q,
        m: 1,
        in_f: ne as u32,
        out_f: qrow as u32,
        w_off: 0,
    });
    g.push(Op::Linear {
        x,
        weight: w_qkv,
        dst: k,
        m: 1,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: (qrow * ne) as u32,
    });
    g.push(Op::Linear {
        x,
        weight: w_qkv,
        dst: v,
        m: 1,
        in_f: ne as u32,
        out_f: kvrow as u32,
        w_off: ((qrow + kvrow) * ne) as u32,
    });
    g.push(Op::Linear {
        x: q,
        weight: w_o,
        dst: y,
        m: 1,
        in_f: qrow as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_qkv {
            TpRole::Column
        } else if tid == w_o {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let lowered = lower_tp_graph(&g, 2, role, |_| false).expect("fused QKV decode lowers cleanly");
    let want = [
        ((qrow / 2) as u32, 0u32),
        ((kvrow / 2) as u32, ((qrow / 2) * ne) as u32),
        ((kvrow / 2) as u32, (((qrow + kvrow) / 2) * ne) as u32),
    ];
    for (idx, &(want_out, want_off)) in want.iter().enumerate() {
        match &lowered.lowered.ops[idx] {
            Op::Linear { out_f, w_off, .. } => {
                assert_eq!(*out_f, want_out, "op {idx} out_f");
                assert_eq!(*w_off, want_off, "op {idx} w_off");
            }
            other => panic!("expected Linear at {idx}, got {other:?}"),
        }
    }
    assert_eq!(lowered.segments, vec![(4, Some(y))]);

    // Odd row offset (3 rows) is refused for world=2 even though 3 * ne = 48 is even.
    let mut bad_rows = g.clone();
    if let Op::Linear { w_off, .. } = &mut bad_rows.ops[1] {
        *w_off = (3 * ne) as u32;
    }
    let err = lower_tp_graph(&bad_rows, 2, role, |_| false)
        .err()
        .expect("odd row w_off must fail for world=2");
    assert!(
        err.to_string().contains("w_off rows=3"),
        "unexpected error: {err}"
    );
}

#[test]
fn fused_gate_up_lowers_linear_gated_act_fused_and_row_down_for_world_2() {
    use infr_core::graph::Activation;

    let batch = 2usize;
    let ne = 8usize;
    let nff = 16usize;

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![batch, ne], DType::F32));
    let w_gu = g.weight(TensorDesc::new(vec![2 * nff, ne], DType::F32));
    let w_down = g.weight(TensorDesc::new(vec![ne, nff], DType::F32));
    let gubuf = g.internal(TensorDesc::new(vec![batch, 2 * nff], DType::F32));
    let actbuf = g.internal(TensorDesc::new(vec![batch, nff], DType::F32));
    let y = g.output(TensorDesc::new(vec![batch, ne], DType::F32));

    g.push(Op::Linear {
        x,
        weight: w_gu,
        dst: gubuf,
        m: batch as u32,
        in_f: ne as u32,
        out_f: (2 * nff) as u32,
        w_off: 0,
    });
    g.push(Op::GatedActFused {
        gu: gubuf,
        dst: actbuf,
        rows: batch as u32,
        nff: nff as u32,
        act: Activation::Silu,
        swiglu_clamp: None,
    });
    g.push(Op::Linear {
        x: actbuf,
        weight: w_down,
        dst: y,
        m: batch as u32,
        in_f: nff as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let role = |tid| {
        if tid == w_gu {
            TpRole::Column
        } else if tid == w_down {
            TpRole::Row
        } else {
            TpRole::Replicated
        }
    };
    let lowered = lower_tp_graph(&g, 2, role, |_| false).expect("fused gate+up lowers cleanly");
    match &lowered.lowered.ops[0] {
        Op::Linear { in_f, out_f, .. } => {
            assert_eq!(*in_f, ne as u32);
            assert_eq!(*out_f, nff as u32, "2*nff / 2 == nff");
        }
        other => panic!("expected Linear at 0, got {other:?}"),
    }
    match &lowered.lowered.ops[1] {
        Op::GatedActFused { rows, nff: got, .. } => {
            assert_eq!(*rows, batch as u32);
            assert_eq!(*got, (nff / 2) as u32);
        }
        other => panic!("expected GatedActFused at 1, got {other:?}"),
    }
    match &lowered.lowered.ops[2] {
        Op::Linear { in_f, out_f, .. } => {
            assert_eq!(*in_f, (nff / 2) as u32);
            assert_eq!(*out_f, ne as u32);
        }
        other => panic!("expected Linear at 2, got {other:?}"),
    }
    assert_eq!(lowered.lowered.desc(gubuf).numel(), batch * nff);
    assert_eq!(lowered.lowered.desc(actbuf).numel(), batch * nff / 2);
    assert_eq!(lowered.segments, vec![(3, Some(y))]);
    assert_eq!(lowered.reduce_spec, Some((batch * ne * 4, DType::F32)));
}

#[test]
fn sharded_copy_strided_rejects_width_or_offset_not_divisible_by_world() {
    let make = |src_off, src_stride, dst_off, dst_stride, n| {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![2, 8], DType::F32));
        let w_col = g.weight(TensorDesc::new(vec![16, 8], DType::F32));
        let src = g.internal(TensorDesc::new(vec![2, 16], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![2, 8], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w_col,
            dst: src,
            m: 2,
            in_f: 8,
            out_f: 16,
            w_off: 0,
        });
        g.push(Op::CopyStrided {
            src,
            src_off,
            src_stride,
            dst,
            dst_off,
            dst_stride,
            rows: 2,
            n,
        });
        (g, w_col)
    };

    for (label, args, needle) in [
        ("src_off", (3, 16, 0, 8, 8), "CopyStrided src_off=3"),
        ("src_stride", (0, 15, 0, 8, 8), "CopyStrided src_stride=15"),
        ("dst_off", (0, 16, 1, 8, 8), "CopyStrided dst_off=1"),
        ("dst_stride", (0, 16, 0, 7, 8), "CopyStrided dst_stride=7"),
        ("n", (0, 16, 0, 8, 7), "CopyStrided n=7"),
    ] {
        let (g, w_col) = make(args.0, args.1, args.2, args.3, args.4);
        let err = lower_tp_graph(
            &g,
            2,
            |tid| {
                if tid == w_col {
                    TpRole::Column
                } else {
                    TpRole::Replicated
                }
            },
            |_| false,
        )
        .err()
        .unwrap_or_else(|| panic!("expected CopyStrided {label} mismatch to fail"));
        let msg = err.to_string();
        assert!(msg.contains(needle), "{label}: unexpected error: {msg}");
        assert!(
            msg.contains("not divisible by world 2"),
            "{label}: unexpected error: {msg}"
        );
    }
}

/// `Op::Attention` with `sinks: Some(_)` halves `sinks` alongside `n_head` when `sinks` is
/// column-sharded by head, and refuses a replicated `sinks` tensor on sharded attention.
#[test]
fn tp_lowers_attention_sinks_column_sharded_by_head() {
    use infr_core::graph::AttnMask;

    let (ne, n_head, n_kv, head_dim) = (16usize, 4usize, 2usize, 4usize);
    let qrow = n_head * head_dim;
    let kvrow = n_kv * head_dim;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let w_q = g.weight(TensorDesc::new(vec![qrow, ne], DType::Q8_0));
    let w_o = g.weight(TensorDesc::new(vec![ne, qrow], DType::Q8_0));
    let sinks = g.weight(TensorDesc::new(vec![n_head], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![4, kvrow], DType::F16));
    let v_cache = g.input(TensorDesc::new(vec![4, kvrow], DType::F16));
    let q = g.internal(TensorDesc::new(vec![1, qrow], DType::F32));
    let attn_out = g.internal(TensorDesc::new(vec![1, qrow], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, ne], DType::F32));

    g.push(Op::Linear {
        x,
        weight: w_q,
        dst: q,
        m: 1,
        in_f: ne as u32,
        out_f: qrow as u32,
        w_off: 0,
    });
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst: attn_out,
        rows: 1,
        kv_len: 1,
        n_head: n_head as u32,
        n_kv: n_kv as u32,
        head_dim: head_dim as u32,
        scale: 0.5,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: Some(sinks),
        key_bias: None,
        comp: None,
    });
    g.push(Op::Linear {
        x: attn_out,
        weight: w_o,
        dst: y,
        m: 1,
        in_f: qrow as u32,
        out_f: ne as u32,
        w_off: 0,
    });

    let is_kv = |tid| tid == k_cache || tid == v_cache;
    let lowered = lower_tp_graph(
        &g,
        2,
        |tid| {
            if tid == w_q || tid == sinks {
                TpRole::Column
            } else if tid == w_o {
                TpRole::Row
            } else {
                TpRole::Replicated
            }
        },
        is_kv,
    )
    .expect("column-sharded attention sinks must lower cleanly under TP");

    assert_eq!(lowered.lowered.desc(sinks).numel(), n_head / 2);
    match lowered.lowered.ops[1] {
        Op::Attention {
            n_head: nh,
            n_kv: nkv,
            sinks: sk,
            ..
        } => {
            assert_eq!(nh, (n_head / 2) as u32);
            assert_eq!(nkv, (n_kv / 2) as u32);
            assert_eq!(sk, Some(sinks));
        }
        ref other => panic!("expected Attention at op 1, got {other:?}"),
    }

    let err = lower_tp_graph(
        &g,
        2,
        |tid| {
            if tid == w_q {
                TpRole::Column
            } else if tid == w_o {
                TpRole::Row
            } else {
                TpRole::Replicated
            }
        },
        is_kv,
    )
    .err()
    .expect("replicated sinks on sharded attention must be refused");
    assert!(
        err.to_string()
            .contains("Attention sinks must be column-sharded"),
        "unexpected error: {err}"
    );
}
