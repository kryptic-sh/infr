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
