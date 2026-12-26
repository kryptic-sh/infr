use super::*;

/// A precision the report files under `m`, for an op of `role`.
fn prec(m: Math, role: OpRole) -> Precision {
    if !matches!(role, OpRole::Linear | OpRole::Router) {
        let r = if m == Math::F32 {
            Round::None
        } else {
            Round::F16
        };
        return Precision::Attention {
            q: Round::F16,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s: r,
            p: r,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
            kv_tile_aligned: false,
        };
    }
    let quant = |block, variant| Act::Int8 {
        quant: Int8Quant {
            block,
            variant,
            scale: ScaleType::F16,
            rounding: QRound::TiesEven,
        },
        fused: false,
    };
    let act = match m {
        Math::F32 => Act::F32,
        Math::F16Operand => Act::F16,
        Math::Bf16Operand => Act::Bf16,
        Math::Fp8 => Act::Fp8,
        Math::Int8(Int8Act::Block32) => quant(Int8Block::B32, Int8Variant::Plain),
        Math::Int8(Int8Act::Block32Outlier) => quant(Int8Block::B32, Int8Variant::Outlier),
        Math::Int8(Int8Act::Block32TwoCode) => quant(Int8Block::B32, Int8Variant::TwoCode),
        Math::Int8(Int8Act::Row) => quant(Int8Block::Row, Int8Variant::Plain),
    };
    Precision::Linear {
        act,
        weight: Weight::Widened,
        acc: Acc::F32,
    }
}

/// A tag of an op of its own (each call takes the next op index).
fn tag(phase: Phase, role: OpRole, math: Option<Math>, kernel: &'static str) -> DispatchTag {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    DispatchTag {
        phase,
        role,
        op: "Op",
        graph: 0,
        index: NEXT.fetch_add(1, Ordering::Relaxed),
        part: Part::Whole,
        prec: math.map(|m| prec(m, role)),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    }
}

const B32: Math = Math::Int8(Int8Act::Block32);

#[test]
fn the_coarsest_class_wins() {
    let tags = [
        tag(Phase::Prefill, OpRole::Linear, Some(Math::F32), "a"),
        tag(
            Phase::Prefill,
            OpRole::Attention,
            Some(Math::F16Operand),
            "b",
        ),
        tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "c"),
        tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "d"),
    ];
    let r = PrecisionReport::from_tags(&tags, &[], &[]);
    assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
    assert_eq!(r.decode.effective(), Some(MathClass::F32));
    let mut int8 = tags.to_vec();
    int8.push(tag(Phase::Decode, OpRole::Linear, Some(B32), "e"));
    let r = PrecisionReport::from_tags(&int8, &[], &[]);
    assert_eq!(r.decode.effective(), Some(MathClass::Int8));
    assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
    let fp8 = [tag(Phase::Prefill, OpRole::Linear, Some(Math::Fp8), "f")];
    let mut all = int8.clone();
    all.extend(fp8);
    let r = PrecisionReport::from_tags(&all, &[], &[]);
    assert_eq!(r.prefill.effective(), Some(MathClass::Fp8));
    assert!(MathClass::F32 < MathClass::F16Operand && MathClass::F16Operand < MathClass::Int8);
}

#[test]
fn mixed_is_more_than_one_linear_class() {
    // Attention in another class than the Linears is not mixing: only the Linears count.
    let one = [
        tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq"),
        tag(
            Phase::Prefill,
            OpRole::Linear,
            Some(Math::Int8(Int8Act::Row)),
            "i8cm_row",
        ),
        tag(
            Phase::Prefill,
            OpRole::Attention,
            Some(Math::F16Operand),
            "fa",
        ),
        tag(Phase::Prefill, OpRole::Linear, None, "quant_q8"),
    ];
    let r = PrecisionReport::from_tags(&one, &[], &[]);
    assert!(!r.prefill.mixed(), "two int8 quantizers are one class");
    assert!(!r.mixed());
    let mut two = one.to_vec();
    two.push(tag(
        Phase::Prefill,
        OpRole::Linear,
        Some(Math::F32),
        "kq_fma",
    ));
    let r = PrecisionReport::from_tags(&two, &[], &[]);
    assert!(r.prefill.mixed() && r.mixed() && !r.decode.mixed());
    assert_eq!(
        r.prefill.linear_kernels(),
        vec![
            (Math::F32, "kq_fma"),
            (B32, "mmq"),
            (Math::Int8(Int8Act::Row), "i8cm_row")
        ]
    );
    let text = r.to_string();
    assert!(text.contains("prefill: Int8 MIXED;"), "{text}");
    assert!(text.contains("kq_fma=F32"), "{text}");
    // f16 operands beside f32 is mixing too.
    let float = [
        tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv"),
        tag(Phase::Decode, OpRole::Linear, Some(Math::F16Operand), "cm"),
    ];
    assert!(PrecisionReport::from_tags(&float, &[], &[]).decode.mixed());
}

#[test]
fn kv_formats_untagged_ops_and_merging() {
    let mut w = tag(Phase::Decode, OpRole::KvWrite, None, "store_q8");
    w.kv = Some(DType::Q8_0);
    let mut a = tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "split");
    a.kv = Some(DType::F16);
    let u = Untagged {
        phase: Phase::Decode,
        role: OpRole::Linear,
        op: "Linear",
        kernel: Some("gemv"),
    };
    let r = PrecisionReport::from_tags(&[w, a], &[u], &[]);
    assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
    assert_eq!(
        r.decode.untagged,
        vec![(OpRole::Linear, "Linear", Some("gemv"))]
    );
    assert_eq!(
        r.untagged().collect::<Vec<_>>(),
        vec![(Phase::Decode, OpRole::Linear, "Linear", Some("gemv"))]
    );
    assert!(r.prefill.is_empty());
    assert!(r.to_string().contains("UNTAGGED Linear (Linear) gemv"));
    let mut m = PrecisionReport::from_tags(
        &[tag(Phase::Decode, OpRole::Linear, Some(B32), "mmv")],
        &[],
        &[],
    );
    assert!(!m.decode.mixed());
    m.merge(&PrecisionReport::from_tags(
        &[tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "fma")],
        &[],
        &[],
    ));
    assert!(m.decode.mixed(), "a union over prompts sees both classes");
}

const PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

fn int8(quant: Int8Quant) -> Precision {
    Precision::Linear {
        act: Act::Int8 {
            quant,
            fused: false,
        },
        weight: Weight::Int8Codes { min: MinSum::None },
        acc: Acc::I32,
    }
}

/// Each precision files under the data type of the arithmetic its kernels run.
#[test]
fn a_precision_files_under_its_data_type() {
    let outlier = Int8Quant {
        variant: Int8Variant::Outlier,
        ..PLAIN
    };
    let row = Int8Quant {
        block: Int8Block::Row,
        ..PLAIN
    };
    assert_eq!(int8(PLAIN).math(), B32);
    assert_eq!(int8(outlier).math(), Math::Int8(Int8Act::Block32Outlier));
    assert_eq!(int8(row).math(), Math::Int8(Int8Act::Row));
    let coopmat = Precision::Linear {
        act: Act::F16,
        weight: Weight::f16_from(DType::Q4K),
        acc: Acc::F32,
    };
    assert_eq!(coopmat.math(), Math::F16Operand);
    let row_scaled = Precision::Linear {
        act: Act::F16RowScaled,
        weight: Weight::f16_from(DType::Q4K),
        acc: Acc::F32,
    };
    assert_eq!(row_scaled.math(), Math::F16Operand);
    assert!(!row_scaled.accepts(Rounds::F16));
    assert!(row_scaled.accepts(Rounds::ActF16RowScaled));
    assert!(!coopmat.accepts(Rounds::ActF16RowScaled));
    assert!(row_scaled.needs().is_none());
    assert_eq!(Weight::f16_from(DType::F16), Weight::F16 { exact: true });
    assert_eq!(Weight::bf16_from(DType::F16), Weight::Bf16 { exact: false });
    let attn = |s, p| Precision::Attention {
        q: Round::F16,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s,
        p,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };
    assert_eq!(attn(Round::None, Round::None).math(), Math::F32);
    assert_eq!(attn(Round::None, Round::F16).math(), Math::F16Operand);
    assert_eq!(attn(Round::F16, Round::F16).math(), Math::F16Operand);
}

/// A reader accepts the rounding its declaration names and refuses another quantizer's: the
/// check a mis-tagged GEMM fails.
#[test]
fn a_reader_accepts_only_the_rounding_it_declares() {
    let outlier = Int8Quant {
        variant: Int8Variant::Outlier,
        ..PLAIN
    };
    assert!(int8(PLAIN).accepts(Rounds::ActInt8(PLAIN)));
    assert!(!int8(PLAIN).accepts(Rounds::ActInt8(outlier)));
    let f32 = prec(Math::F32, OpRole::Linear);
    assert!(!f32.accepts(Rounds::ActInt8(PLAIN)));
    assert!(!f32.accepts(Rounds::F16), "f16 activations read as f32");
    assert!(prec(Math::F16Operand, OpRole::Linear).accepts(Rounds::F16));
    let fused = Precision::Linear {
        act: Act::Int8 {
            quant: PLAIN,
            fused: true,
        },
        weight: Weight::Int8Codes { min: MinSum::None },
        acc: Acc::I32,
    };
    assert!(!fused.accepts(Rounds::ActInt8(PLAIN)));
    assert!(fused.needs().is_none());
    assert!(int8(PLAIN).needs().unwrap()(Rounds::ActInt8(outlier)));
    assert!(!int8(PLAIN).needs().unwrap()(Rounds::F16));
    let flash = prec(Math::F16Operand, OpRole::Attention);
    assert!(flash.accepts(Rounds::ProbsF16) && flash.accepts(Rounds::KvDequantF16));
    assert!(!prec(Math::F32, OpRole::Attention).accepts(Rounds::ProbsF16));
    let inline = Precision::Attention {
        q: Round::F16,
        k: KvRead::F16Inline,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };
    assert!(!inline.accepts(Rounds::KvDequantF16));
    assert!(inline.accepts(Rounds::Kv {
        src: Round::F16,
        dst: DType::Q4_0
    }));
}

/// The ops map keeps each op's precisions and roundings by index; two precisions in one part
/// of one op are a conflict, in different parts they are not; a merge keeps each run's.
#[test]
fn ops_are_kept_by_index_and_conflicts_by_part() {
    use crate::emulate::order::{Int8Order, Lanes, Term};
    let t = |index, part, prec, rounds, kernel| DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Linear,
        op: "MoeFfn",
        graph: 0,
        index,
        part,
        prec,
        rounds,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    };
    let f32 = prec(Math::F32, OpRole::Linear);
    let tags = [
        t(7, Part::Router, Some(f32), None, "gemv"),
        t(
            7,
            Part::ExpertsGateUp,
            None,
            Some(Rounds::ActInt8(PLAIN)),
            "quant_q8",
        ),
        t(7, Part::ExpertsGateUp, Some(int8(PLAIN)), None, "mmq"),
        t(7, Part::ExpertsDown, Some(int8(PLAIN)), None, "mmq"),
    ];
    let r = PrecisionReport::from_tags(&tags, &[], &[]);
    let e = &r.prefill.ops[&(0, 7)];
    assert_eq!(e.name, "MoeFfn");
    assert_eq!(e.math.len(), 3);
    assert_eq!(e.rounds, vec![(Rounds::ActInt8(PLAIN), "quant_q8")]);
    assert!(r.prefill.conflicts.is_empty(), "{}", r.prefill);
    let mut two = tags.to_vec();
    two.push(t(7, Part::ExpertsDown, Some(f32), None, "fma"));
    two.push(t(9, Part::Whole, Some(f32), None, "gemv"));
    let c = PrecisionReport::from_tags(&two, &[], &[]);
    assert_eq!(c.prefill.conflicts, vec![(0, 7, Part::ExpertsDown)]);
    assert_eq!(
        c.conflicts().collect::<Vec<_>>(),
        vec![(Phase::Prefill, 0, 7, Part::ExpertsDown)]
    );
    assert!(
        c.to_string()
            .contains("CONFLICT op 7@0000000000000000 ExpertsDown"),
        "{c}"
    );
    // Merged runs keep their own conflicts and add none of their own.
    let mut m = r.clone();
    m.merge(&PrecisionReport::from_tags(
        &[t(7, Part::ExpertsDown, Some(f32), None, "fma")],
        &[],
        &[],
    ));
    assert!(m.prefill.conflicts.is_empty());
    assert_eq!(m.prefill.ops[&(0, 7)].math.len(), 4);
    m.merge(&c);
    assert_eq!(m.prefill.conflicts, vec![(0, 7, Part::ExpertsDown)]);
    // And each run's orders, sorted, whichever run came first.
    let lanes = |n| ReduceOrder::Int8Lanes {
        order: Int8Order {
            lanes: Lanes::Strided(n),
            term: Term::ScaledThenMinusMin,
        },
        form: Term::ScaledThenMinusMin.form(),
    };
    let run = |n, kernel| {
        let tag = DispatchTag {
            order: Some(lanes(n)),
            ..t(7, Part::ExpertsDown, Some(int8(PLAIN)), None, kernel)
        };
        PrecisionReport::from_tags(&[tag], &[], &[])
    };
    let mut merged = run(64, "b");
    merged.merge(&run(16, "a"));
    assert_eq!(
        merged.prefill.ops[&(0, 7)].orders,
        vec![
            (Part::ExpertsDown, lanes(16), "a"),
            (Part::ExpertsDown, lanes(64), "b")
        ]
    );
}

/// An op whose forwards each declared one precision, but not the same one, is kept forward by
/// forward and is no conflict; one forward declaring two still is, and is not kept by
/// forward; an op every forward of which declared alike is not kept by forward.
#[test]
fn an_op_that_differs_only_between_forwards_is_kept_by_forward_not_refused() {
    let t = |index, prec, kernel| DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Linear,
        op: "Linear",
        graph: 5,
        index,
        part: Part::Whole,
        prec: Some(prec),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    };
    let f32 = prec(Math::F32, OpRole::Linear);
    let (a, b, same) = (
        t(3, int8(PLAIN), "mmq"),
        t(3, f32, "gemv"),
        t(4, f32, "gemv"),
    );
    let r = PrecisionReport::from_forward_tags(
        [(0, &a), (0, &same), (1, &b), (1, &same)],
        [],
        &[],
        &[],
    );
    assert!(r.prefill.conflicts.is_empty(), "{r}");
    assert_eq!(
        r.prefill.forwards.keys().copied().collect::<Vec<_>>(),
        vec![(5, 3, 0), (5, 3, 1)]
    );
    assert_eq!(
        r.prefill.forwards[&(5, 3, 0)].math,
        vec![(Part::Whole, int8(PLAIN), "mmq")]
    );
    assert_eq!(
        r.prefill.forwards[&(5, 3, 1)].math,
        vec![(Part::Whole, f32, "gemv")]
    );
    assert_eq!(r.prefill.ops[&(5, 3)].math.len(), 2, "the union keeps both");
    assert!(r.to_string().contains("1 ops by forward"), "{r}");
    // Both in one forward: a conflict, refused whole rather than kept by forward.
    let one = PrecisionReport::from_forward_tags([(0, &a), (1, &a), (1, &b)], [], &[], &[]);
    assert_eq!(one.prefill.conflicts, vec![(5, 3, Part::Whole)]);
    assert!(one.prefill.forwards.is_empty(), "{one}");
    assert!(!one.to_string().contains("by forward"), "{one}");
}

/// An op whose forwards declared one precision but rounded differently (a dequantizing
/// prepass in one, none in the other) is kept forward by forward; so is one whose forwards
/// read different KV formats.
#[test]
fn an_op_whose_forwards_round_differently_is_kept_by_forward() {
    let attn = Precision::Attention {
        q: Round::F16,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };
    let t = |prec, rounds, kv, kernel| DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Attention,
        op: "Attention",
        graph: 5,
        index: 6,
        part: Part::Whole,
        prec,
        rounds,
        kv: Some(kv),
        kernel,
        router_row: false,
        order: None,
    };
    let flash = t(Some(attn), None, DType::Q8_0, "flash");
    let deq = t(None, Some(Rounds::KvDequantF16), DType::Q8_0, "dequant");
    let r = PrecisionReport::from_forward_tags([(0, &flash), (0, &deq), (1, &flash)], [], &[], &[]);
    assert!(r.prefill.conflicts.is_empty(), "{r}");
    assert_eq!(
        r.prefill.forwards.keys().copied().collect::<Vec<_>>(),
        vec![(5, 6, 0), (5, 6, 1)]
    );
    assert!(r.prefill.forwards[&(5, 6, 1)].rounds.is_empty());
    let f16_kv = t(Some(attn), None, DType::F16, "flash");
    let r = PrecisionReport::from_forward_tags([(0, &flash), (1, &f16_kv)], [], &[], &[]);
    assert_eq!(r.prefill.forwards.len(), 2, "{r}");
}

/// An inconsistent dispatch shows in its phase, in the report's line and its iterator.
#[test]
fn inconsistent_dispatches_are_reported() {
    let i = Inconsistent {
        phase: Phase::Decode,
        op: "Linear",
        graph: 0,
        index: 3,
        kernel: "mmq",
        declared: int8(PLAIN),
        read: None,
        weight: None,
    };
    let r = PrecisionReport::from_tags(&[], &[], &[i]);
    assert_eq!(r.decode.inconsistent, vec![i]);
    assert!(!r.decode.is_empty());
    assert_eq!(r.inconsistent().count(), 1);
    let text = r.to_string();
    assert!(
        text.contains("INCONSISTENT Linear op 3@0000000000000000 mmq")
            && text.contains("no producer"),
        "{text}"
    );
    let stored = Inconsistent {
        kernel: "native_gemv_f32_v4",
        declared: F32_WEIGHT,
        weight: Some(DType::Q8_0),
        ..i
    };
    let text = PrecisionReport::from_tags(&[], &[], &[stored]).to_string();
    assert!(text.contains("read an F32 weight stored Q8_0"), "{text}");
}

/// One index in two graphs is two ops, never a conflict; the id follows the op kinds, not the
/// shapes, so two chunks of one prefill share it.
#[test]
fn ops_of_two_graphs_are_kept_apart() {
    use crate::TensorDesc;
    use crate::graph::{Graph, Op};
    let mut g = Graph::new();
    let x = g.internal(TensorDesc::new(vec![64], DType::F32));
    let y = g.internal(TensorDesc::new(vec![64], DType::F32));
    let w = g.internal(TensorDesc::new(vec![64], DType::Q4K));
    let lin = |m| Op::Linear {
        x,
        weight: w,
        dst: y,
        m,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    };
    g.push(lin(1));
    let mut chunk = g.clone();
    chunk.ops[0] = lin(32);
    assert_eq!(graph_id(&g), graph_id(&chunk), "two shapes of one forward");
    let mut more = g.clone();
    more.push(lin(1));
    assert_ne!(graph_id(&g), graph_id(&more), "another op list");
    // An MTP verify forward builds the decode graph's ops at k+1 rows.
    let mut verify = g.clone();
    verify.ops[0] = lin(3);
    verify.mtp_verify = true;
    assert_ne!(graph_id(&g), graph_id(&verify), "a verify forward");
    let mut a = tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv");
    let mut c = tag(Phase::Decode, OpRole::Linear, Some(B32), "mmv");
    a.index = 0;
    c.index = 0;
    c.graph = graph_id(&verify);
    let r = PrecisionReport::from_tags(&[a, c], &[], &[]);
    assert_eq!(r.decode.ops.len(), 2);
    assert!(r.decode.conflicts.is_empty(), "{r}");
}

/// Trailing `Op::Copy` ops into a `TensorKind::Output` tensor do not change `graph_id` (so a
/// staged discrete GPU appending an in-graph logits readback copy matches the direct-placement
/// `CpuBackend::reference_emulating` graph), while an `Op::Copy` into a non-`Output` tensor or
/// a non-trailing `Op::Copy` still changes `graph_id`.
#[test]
fn graph_id_ignores_only_trailing_output_copies() {
    use crate::TensorDesc;
    use crate::graph::{Graph, Op};
    let f32_64 = || TensorDesc::new(vec![64], DType::F32);
    let mut base = Graph::new();
    let x = base.internal(f32_64());
    let y = base.output(f32_64());
    let w = base.weight(TensorDesc::new(vec![64], DType::Q4K));
    let lin = |src, dst| Op::Linear {
        x: src,
        weight: w,
        dst,
        m: 1,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    };
    base.push(lin(x, y));

    // 1. Trailing Op::Copy into an Output tensor keeps the exact same graph_id.
    let mut with_trailing_out = base.clone();
    let host_out = with_trailing_out.output(f32_64());
    with_trailing_out.push(Op::Copy {
        src: y,
        src_off: 0,
        dst: host_out,
        dst_off: 0,
        n: 64,
    });
    assert_eq!(
        graph_id(&base),
        graph_id(&with_trailing_out),
        "trailing Output Op::Copy must not change graph_id"
    );

    // 2. Trailing Op::Copy into an Internal (scratch) tensor changes graph_id.
    let mut with_scratch_copy = base.clone();
    let scratch = with_scratch_copy.internal(f32_64());
    with_scratch_copy.push(Op::Copy {
        src: y,
        src_off: 0,
        dst: scratch,
        dst_off: 0,
        n: 64,
    });
    assert_ne!(
        graph_id(&base),
        graph_id(&with_scratch_copy),
        "Op::Copy into Internal scratch must still change graph_id"
    );

    // 3. Non-trailing Op::Copy (even into Output, e.g. h_tap before LM head) changes graph_id.
    let mut with_mid_out_copy = Graph::new();
    let x2 = with_mid_out_copy.internal(f32_64());
    let y2 = with_mid_out_copy.output(f32_64());
    let w2 = with_mid_out_copy.weight(TensorDesc::new(vec![64], DType::Q4K));
    let tap_out = with_mid_out_copy.output(f32_64());
    with_mid_out_copy.push(Op::Copy {
        src: x2,
        src_off: 0,
        dst: tap_out,
        dst_off: 0,
        n: 64,
    });
    with_mid_out_copy.push(Op::Linear {
        x: x2,
        weight: w2,
        dst: y2,
        m: 1,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    });
    assert_ne!(
        graph_id(&base),
        graph_id(&with_mid_out_copy),
        "non-trailing Output Op::Copy shifts op indices and must change graph_id"
    );
}

/// An op's lists do not depend on the order its tags arrived in.
#[test]
fn an_ops_lists_have_a_fixed_order() {
    let t = |part, prec: Option<Precision>, rounds, kv, kernel| DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Attention,
        op: "Attention",
        graph: 1,
        index: 2,
        part,
        prec,
        rounds,
        kv,
        kernel,
        router_row: false,
        order: None,
    };
    let attn = prec(Math::F16Operand, OpRole::Attention);
    let tags = [
        t(Part::Whole, Some(attn), None, Some(DType::Q8_0), "qk"),
        t(
            Part::Whole,
            None,
            Some(Rounds::ProbsF16),
            Some(DType::F16),
            "softmax",
        ),
        t(
            Part::Whole,
            None,
            Some(Rounds::KvDequantF16),
            Some(DType::Q8_0),
            "deq",
        ),
        t(Part::Whole, Some(attn), None, Some(DType::F16), "pv"),
    ];
    let mut rev = tags.to_vec();
    rev.reverse();
    let (a, b) = (
        PrecisionReport::from_tags(&tags, &[], &[]),
        PrecisionReport::from_tags(&rev, &[], &[]),
    );
    assert_eq!(a, b);
    let e = &a.prefill.ops[&(1, 2)];
    assert_eq!(e.math.iter().map(|m| m.2).collect::<Vec<_>>(), ["pv", "qk"]);
    assert_eq!(e.kv, vec![DType::F16, DType::Q8_0]);
}

const F32_WEIGHT: Precision = Precision::Linear {
    act: Act::F32,
    weight: Weight::F32,
    acc: Acc::F32,
};

/// A part is filed as the exempt router only when its precision-table row marks it the router, its
/// kernel allows only f32 activations with f32 weights, and its `OpRole` is `OpRole::Router`. An
/// int8-expert phase with such an f32 router is not mixed; an f32 dense Linear over an F32-stored
/// weight (even on the exact same router-marked kernel), and a router over one on a non-router
/// kernel, are not routers but are exempt as F32-stored Linears; a router over a widened weight
/// still mixes; a router declared int8 (or non-f32) conflicts; and `MoeFfn`'s `OpEntry::role` stays
/// `Linear` regardless of tag arrival order.
#[test]
fn router_exemption_requires_all_three_conditions_and_non_f32_router_conflicts() {
    let mk = |index, role, op, part, prec, kernel, router_row| DispatchTag {
        phase: Phase::Prefill,
        role,
        op,
        graph: 1,
        index,
        part,
        prec: Some(prec),
        rounds: None,
        kv: None,
        kernel,
        router_row,
        order: None,
    };
    let router_ok = mk(
        0,
        OpRole::Router,
        "MoeFfn",
        Part::Router,
        F32_WEIGHT,
        "native_gemv_f32_mrow8_v4",
        true,
    );
    let experts_gu = mk(
        0,
        OpRole::Linear,
        "MoeFfn",
        Part::ExpertsGateUp,
        int8(PLAIN),
        "native_gemm_mmq_q4k_xp",
        false,
    );
    let experts_down = mk(
        0,
        OpRole::Linear,
        "MoeFfn",
        Part::ExpertsDown,
        int8(PLAIN),
        "native_gemm_mmq_q4k_xp",
        false,
    );
    let standalone_route = mk(
        1,
        OpRole::Router,
        "MoeRoute",
        Part::Whole,
        F32_WEIGHT,
        "native_gemv_f32_mrow8_v4",
        true,
    );

    // 1. Int8-expert phase + f32 router -> NOT mixed, no conflicts.
    let clean = PrecisionReport::from_tags(
        &[router_ok, experts_gu, experts_down, standalone_route],
        &[],
        &[],
    );
    assert!(router_ok.is_router_exempt());
    assert!(!router_ok.is_f32_weight_exempt());
    assert!(!router_ok.is_router_conflict());
    assert!(!clean.prefill.mixed(), "{clean}");
    assert!(!clean.mixed(), "{clean}");
    assert_eq!(clean.prefill.linear, vec![B32]);
    assert_eq!(clean.prefill.router, vec![Math::F32]);
    assert_eq!(
        clean.prefill.linear_kernels(),
        vec![(B32, "native_gemm_mmq_q4k_xp")]
    );
    assert_eq!(clean.prefill.effective(), Some(MathClass::Int8));
    assert!(clean.prefill.conflicts.is_empty(), "{clean}");
    assert!(clean.to_string().contains("; router F32;"), "{clean}");
    assert_eq!(clean.prefill.ops[&(1, 0)].role, OpRole::Linear);
    assert_eq!(clean.prefill.ops[&(1, 1)].role, OpRole::Router);
    // Tag order does not change `OpEntry::role` for `MoeFfn`.
    let rev = PrecisionReport::from_tags(
        &[standalone_route, experts_down, experts_gu, router_ok],
        &[],
        &[],
    );
    assert_eq!(clean, rev);

    // 2. Dense f32 Linear over an F32-stored weight on the EXACT SAME router-marked f32
    //    kernel -> not a router, but exempt as an F32-stored Linear: not mixed.
    let dense_f32 = mk(
        2,
        OpRole::Linear,
        "Linear",
        Part::Whole,
        F32_WEIGHT,
        "native_gemv_f32_mrow8_v4",
        true,
    );
    assert!(!dense_f32.is_router_exempt());
    assert!(dense_f32.is_f32_weight_exempt());
    assert!(!dense_f32.is_router_conflict());
    let with_dense =
        PrecisionReport::from_tags(&[router_ok, experts_gu, experts_down, dense_f32], &[], &[]);
    assert!(!with_dense.prefill.mixed(), "{with_dense}");
    assert!(with_dense.prefill.conflicts.is_empty(), "{with_dense}");
    assert_eq!(
        with_dense.prefill.linear_kernels(),
        vec![(B32, "native_gemm_mmq_q4k_xp")]
    );
    assert_eq!(
        with_dense.prefill.f32_weight,
        vec!["native_gemv_f32_mrow8_v4"]
    );

    // 3a. Router on a non-router kernel (condition 1 missing) -> not the exempt router, but
    //     its weight is stored F32, so it is exempt as an F32-stored Linear: not mixed.
    let unrouted_row = mk(
        0,
        OpRole::Router,
        "MoeFfn",
        Part::Router,
        F32_WEIGHT,
        "native_gemm_fma_f32",
        false,
    );
    assert!(!unrouted_row.is_router_exempt());
    assert!(unrouted_row.is_f32_weight_exempt());
    assert!(!unrouted_row.is_router_conflict());
    let r_unrouted =
        PrecisionReport::from_tags(&[unrouted_row, experts_gu, experts_down], &[], &[]);
    assert!(!r_unrouted.prefill.mixed(), "{r_unrouted}");
    assert!(r_unrouted.prefill.router.is_empty());
    assert_eq!(
        r_unrouted.prefill.linear_kernels(),
        vec![(B32, "native_gemm_mmq_q4k_xp")]
    );
    assert_eq!(r_unrouted.prefill.f32_weight, vec!["native_gemm_fma_f32"]);

    // 3b. Router with non-f32 weights (Widened, e.g. Q8_0/BF16, condition 2 missing) -> NOT exempt, mixed.
    let widened_router = mk(
        0,
        OpRole::Router,
        "MoeFfn",
        Part::Router,
        prec(Math::F32, OpRole::Router),
        "native_q8_0",
        false,
    );
    assert!(!widened_router.is_router_exempt());
    assert!(!widened_router.is_f32_weight_exempt());
    assert!(!widened_router.is_router_conflict());
    let r_widened =
        PrecisionReport::from_tags(&[widened_router, experts_gu, experts_down], &[], &[]);
    assert!(r_widened.prefill.mixed(), "{r_widened}");
    assert!(r_widened.prefill.router.is_empty());
    assert_eq!(
        r_widened.prefill.linear_kernels(),
        vec![(Math::F32, "native_q8_0"), (B32, "native_gemm_mmq_q4k_xp")]
    );

    // 4. Router declared int8 (on either a router row or an int8 row) -> CONFLICTS.
    for (router_row, kernel) in [
        (true, "native_gemv_f32_v4"),
        (false, "native_mmv_mrow_q4_0"),
    ] {
        let int8_router = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            int8(PLAIN),
            kernel,
            router_row,
        );
        assert!(!int8_router.is_router_exempt());
        assert!(int8_router.is_router_conflict());
        let r = PrecisionReport::from_tags(&[int8_router, experts_gu, experts_down], &[], &[]);
        assert_eq!(r.prefill.conflicts, vec![(1, 0, Part::Router)], "{r}");
        assert!(r.prefill.router.is_empty());
    }

    // 5. Router declared f16-operand -> CONFLICTS; router_row with Weight::Widened -> CONFLICTS.
    let f16_router = mk(
        0,
        OpRole::Router,
        "MoeFfn",
        Part::Router,
        prec(Math::F16Operand, OpRole::Router),
        "native_gemm_f16",
        false,
    );
    assert!(f16_router.is_router_conflict());
    let widened_claimed_router = mk(
        0,
        OpRole::Router,
        "MoeFfn",
        Part::Router,
        prec(Math::F32, OpRole::Router),
        "native_gemv_f16_anyk",
        true,
    );
    assert!(!widened_claimed_router.is_router_exempt());
    assert!(widened_claimed_router.is_router_conflict());
    let r = PrecisionReport::from_tags(&[f16_router], &[], &[]);
    assert_eq!(r.prefill.conflicts, vec![(1, 0, Part::Router)]);
}

/// A dense Linear op of its own declaring `prec` on `kernel`.
fn linear_tag(phase: Phase, prec: Precision, kernel: &'static str) -> DispatchTag {
    DispatchTag {
        prec: Some(prec),
        ..tag(phase, OpRole::Linear, None, kernel)
    }
}

/// A Linear whose weight the file stores F32 (Bonsai-2's `ssm_alpha` / `ssm_beta`, which have no
/// int8 form) computed in f32 beside int8 Linears does not mix the phase. It is kept out of
/// `linear` and the mixed kernel list, counts toward the effective class, and its op keeps its F32
/// precision for the emulation.
#[test]
fn an_f32_stored_linear_beside_int8_linears_does_not_mix_the_phase() {
    let int8 = tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq");
    let f32_stored = linear_tag(Phase::Prefill, F32_WEIGHT, "native_gemv_f32_v4");
    assert!(f32_stored.is_f32_weight_exempt());
    let r = PrecisionReport::from_tags(&[int8, f32_stored], &[], &[]);
    assert!(!r.prefill.mixed(), "{r}");
    assert!(!r.mixed(), "{r}");
    assert_eq!(r.prefill.linear, vec![B32]);
    assert_eq!(r.prefill.linear_kernels(), vec![(B32, "mmq")]);
    assert_eq!(r.prefill.f32_weight, vec!["native_gemv_f32_v4"]);
    assert_eq!(r.prefill.effective(), Some(MathClass::Int8));
    assert_eq!(
        r.prefill.ops[&(0, f32_stored.index)].math,
        vec![(Part::Whole, F32_WEIGHT, "native_gemv_f32_v4")]
    );
    let text = r.to_string();
    assert!(text.contains("prefill: Int8; linear Int8/b32; f32-weight native_gemv_f32_v4;"));
    // A merged report keeps it out of `mixed` too.
    let mut merged = r.clone();
    merged.merge(&PrecisionReport::from_tags(&[f32_stored], &[], &[]));
    assert!(!merged.prefill.mixed(), "{merged}");
    assert_eq!(merged.prefill.f32_weight, vec!["native_gemv_f32_v4"]);

    // A phase whose only Linears are over F32-stored weights classifies as F32, not empty.
    let alone = PrecisionReport::from_tags(&[f32_stored], &[], &[]);
    assert!(!alone.prefill.is_empty());
    assert!(!alone.prefill.mixed());
    assert!(alone.prefill.linear.is_empty());
    assert_eq!(alone.prefill.effective(), Some(MathClass::F32));
}

/// Not covered by the exemption: a quantized weight (Qwen3.5's Q8_0 `ssm_alpha`) a kernel
/// decodes to f32 because of a shape gate or a route mixes the phase, and so does an
/// F32-stored weight computed in a narrower type than f32.
#[test]
fn an_f32_computed_linear_over_a_quantized_weight_still_mixes_the_phase() {
    let int8 = tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq");
    let widened = linear_tag(
        Phase::Prefill,
        prec(Math::F32, OpRole::Linear),
        "native_q8_0",
    );
    assert!(!widened.is_f32_weight_exempt());
    let r = PrecisionReport::from_tags(&[int8, widened], &[], &[]);
    assert!(r.prefill.mixed(), "{r}");
    assert!(r.prefill.f32_weight.is_empty());
    assert_eq!(
        r.prefill.linear_kernels(),
        vec![(Math::F32, "native_q8_0"), (B32, "mmq")]
    );
    let f16_on_f32 = Precision::Linear {
        act: Act::F16,
        weight: Weight::F16 { exact: false },
        acc: Acc::F32,
    };
    let narrowed = linear_tag(Phase::Prefill, f16_on_f32, "native_gemm_f16");
    assert!(!narrowed.is_f32_weight_exempt());
    let r = PrecisionReport::from_tags(&[int8, narrowed], &[], &[]);
    assert!(r.prefill.mixed(), "{r}");
}

#[test]
fn classify_marks_moe_route_as_router_and_linear_and_moe_ffn_as_linear() {
    use crate::TensorDesc;
    use crate::graph::{Graph, MoeGating, Op};
    let mut g = Graph::new();
    let x = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
    let w = g.weight(TensorDesc::new(vec![4, 64], DType::F32));
    let y = g.output(TensorDesc::new(vec![1, 4], DType::F32));
    let ids = g.output(TensorDesc::new(vec![1, 2], DType::F32));
    let lin = Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 1,
        in_f: 64,
        out_f: 4,
        w_off: 0,
    };
    let route = Op::MoeRoute {
        router_x: x,
        router: w,
        exp_probs_b: None,
        router_b: None,
        dst_ids: ids,
        dst_scores: None,
        ne: 64,
        n_expert: 4,
        n_used: 2,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    };
    assert_eq!(
        classify(&g, &lin),
        Some((OpRole::Linear, "Linear", [None, None]))
    );
    assert_eq!(
        classify(&g, &route),
        Some((OpRole::Router, "MoeRoute", [None, None]))
    );
}

#[test]
fn a_canvas_step_files_under_its_own_phase() {
    let int8 = tag(Phase::Denoise, OpRole::Linear, Some(B32), "mmq");
    let float = tag(Phase::Denoise, OpRole::Linear, Some(Math::F32), "fma");
    let per_token = tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv");
    let untagged = Untagged {
        phase: Phase::Denoise,
        role: OpRole::Attention,
        op: "Attention",
        kernel: Some("attn"),
    };
    let r = PrecisionReport::from_tags([&int8, &float, &per_token], [&untagged], &[]);
    assert_eq!(r.denoise.linear, vec![Math::F32, B32], "{r}");
    assert_eq!(r.decode.linear, vec![Math::F32], "{r}");
    assert!(r.prefill.is_empty(), "{r}");
    assert!(r.mixed(), "only the canvas steps mix");
    assert_eq!(r.phase(Phase::Denoise), &r.denoise);
    assert_eq!(
        r.untagged().map(|u| u.0).collect::<Vec<_>>(),
        [Phase::Denoise]
    );
    let line = r.to_string();
    assert!(
        line.contains("\ndenoise: ") && line.contains("\n  denoise linear kernels: "),
        "{line}"
    );

    let without = PrecisionReport::from_tags([&per_token], [], &[]);
    let line = without.to_string();
    assert!(
        !line.contains("denoise") && line.contains("\ndecode: "),
        "{line}"
    );
    let mut merged = without;
    merged.merge(&r);
    assert_eq!(merged.denoise, r.denoise);
}
