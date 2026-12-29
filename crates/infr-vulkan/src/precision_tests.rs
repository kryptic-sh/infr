use super::*;
use infr_core::emulate::order::{Int8Order, Lanes, Term};
use infr_core::precision::{Inconsistent, Int8Act, Math};
use infr_core::{TensorDesc, TensorId};

/// A graph holding one Linear and one Attention over a q8_0 K and an f16 V cache.
pub(super) fn graph() -> (Graph, Op, Op) {
    let mut g = Graph::new();
    let t = |g: &mut Graph, dt| g.internal(TensorDesc::new(vec![64], dt));
    let (x, w, y) = (
        t(&mut g, DType::F32),
        t(&mut g, DType::Q4K),
        t(&mut g, DType::F32),
    );
    let (k, v) = (t(&mut g, DType::Q8_0), t(&mut g, DType::F16));
    let lin = Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 1,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    };
    let attn = Op::Attention {
        q: x,
        k_cache: k,
        v_cache: v,
        dst: y,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 64,
        scale: 1.0,
        mask: infr_core::AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    };
    (g, lin, attn)
}

/// Buffers standing for the activation `x`, its int8 codes `qa`, and an output `y`.
pub(super) const X: BufKey = (1, 0);
const QA: BufKey = (2, 0);
pub(super) const Y: BufKey = (3, 0);

/// The output a GEMM under test writes.
const OUT: BufKey = (4, 0);

/// A fused producer of [`X`]: the f32 result [`Y`], then the codes [`QA`] with their scales and
/// sums.
fn run_fused(log: &PrecisionLog) {
    let quantized = Mark::RoundsTail(Rounds::ActInt8(Q8_PLAIN), Outputs::RESULT_THEN_Q8);
    run(log, quantized, "rmsnorm_q8", &[X], &[Y, QA, (5, 0), (6, 0)]);
}

/// A dispatch of `kernel` marked `m`, reading `reads` and writing `writes`.
pub(super) fn run(
    log: &PrecisionLog,
    m: Mark,
    kernel: &'static str,
    reads: &[BufKey],
    writes: &[BufKey],
) {
    log.mark_next(m);
    let all: Vec<BufKey> = reads.iter().chain(writes).copied().collect();
    log.dispatched(kernel, &all, writes.len());
}

/// The subgroup tree and the int8 GEMVs' block terms are measured on RDNA2, RDNA3 and RDNA4
/// under RADV at 32- or 64-wide subgroups: every other device declares no order, so its reports and
/// reference cache keys say nothing about it.
#[test]
fn only_measured_devices_declare_int8_orders() {
    use crate::tuning::tests::{fixture, fixtures};
    let measured = |f: fn(&DeviceFacts) -> bool| -> Vec<String> {
        fixtures()
            .into_iter()
            .filter(|(_, facts)| f(facts))
            .map(|(id, _)| id)
            .collect()
    };
    assert_eq!(
        measured(measures_subgroup_tree),
        ["rx7900xtx-radv", "rx9060xt-radv", "raphael-igpu-radv"]
    );
    assert_eq!(
        measured(|d| int8_reading(d).is_some()),
        ["rx7900xtx-radv", "rx9060xt-radv", "raphael-igpu-radv"]
    );
    let raphael = fixture("raphael-igpu-radv");
    for (subgroup_min, subgroup_max, wave64) in [
        (16, 64, false),
        (8, 32, false),
        (32, 128, false),
        (0, 0, false),
        (64, 64, true),
    ] {
        let facts = DeviceFacts {
            subgroup_min,
            subgroup_max,
            wave64,
            ..raphael.clone()
        };
        assert!(!measures_subgroup_tree(&facts), "{facts:?}");
        assert!(int8_reading(&facts).is_none(), "{facts:?}");
    }
    let log = PrecisionLog::default();
    log.resolve_orders(&raphael);
    assert_eq!(log.int8_reading(), Some(&RADV_RDNA2));
    log.resolve_orders(&fixture("rx9060xt-amdwin"));
    assert_eq!(log.int8_reading(), None);
    log.resolve_orders(&fixture("rx9060xt-radv"));
    assert_eq!(log.int8_reading(), Some(&RADV_RDNA4));
    log.resolve_orders(&fixture("rx7900xtx-radv"));
    assert_eq!(log.int8_reading(), Some(&RADV_RDNA3));
}

/// The form an int8 GEMV files for each format under RADV's RDNA2, RDNA3 and RDNA4 readings,
/// at both builds:
/// only Q4_K's term takes a minimum off, only Q6_K's has two scales, and a format with no order
/// files none.
#[test]
fn each_format_files_its_own_int8_form() {
    use crate::recorder::mmv_mrow_declared;
    let halves = Form::Halves {
        inner: HalfFused::Second,
        outer_fused: true,
    };
    for (dtype, form) in [
        (DType::Q4_0, Some(Form::MinAfterDotFused)),
        (DType::Q5_0, Some(Form::MinAfterDotFused)),
        (DType::Q8_0, Some(Form::MinAfterDotFused)),
        (DType::Q4K, Some(Form::MinAfterBothFused)),
        (DType::Q6K, Some(halves)),
        (DType::Q2_0, Some(Form::MinAfterDotFused)),
        (DType::Pq2_0, Some(Form::MinAfterDotFused)),
        (DType::Q5K, None),
        (DType::Q2K, None),
    ] {
        for (reading, outs) in [RADV_RDNA2, RADV_RDNA3, RADV_RDNA4]
            .iter()
            .flat_map(|r| [(r, 2), (r, 4)])
        {
            let filed = mmv_mrow_declared(reading, dtype, outs)
                .map(|ReduceOrder::Int8Lanes { form, .. }| form);
            assert_eq!(filed, form, "{dtype:?} outs={outs}");
        }
    }
}

/// A mark with an order keeps it for a dispatcher that re-marks its chunks, and files it beside
/// the precision.
#[test]
fn a_marks_order_is_re_marked_and_filed() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 0, &lin);
    let order = ReduceOrder::Int8Lanes {
        order: Int8Order {
            lanes: Lanes::Strided(64),
            term: Term::ScaledThenMinusMin,
        },
        form: Term::ScaledThenMinusMin.form(),
    };
    log.mark_next(Mark::Ordered(int8(Q8_PLAIN), order));
    let mark = log.pending().expect("marked");
    run(&log, mark, "first", &[QA], &[Y]);
    run(&log, mark, "second", &[QA], &[Y]);
    let tags = log.tags();
    assert_eq!(tags.len(), 2, "{tags:?}");
    for t in tags {
        assert_eq!(
            (t.prec, t.order),
            (Some(int8(Q8_PLAIN)), Some(order)),
            "{t:?}"
        );
    }
}

/// A mark lands on the dispatch after it and no other; the phase, op index and KV formats are
/// the open op's; nothing is filed while off.
#[test]
fn marks_file_under_the_open_op() {
    let (g, lin, attn) = graph();
    let log = PrecisionLog::default();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "k", &[X], &[Y]);
    assert_eq!(log.report(), PrecisionReport::default(), "filed while off");
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 4, &lin);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "quant_q8",
        &[X],
        &[QA],
    );
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
    run(&log, Mark::Neutral, "reduce", &[Y], &[Y]);
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 9, &attn);
    run(&log, Mark::Math(ATTN_F32), "split", &[X], &[Y]);
    log.end_op();
    let r = log.report();
    assert_eq!(r.prefill.linear, vec![Math::Int8(Int8Act::Block32)]);
    assert_eq!(
        r.prefill.linear_kernels(),
        vec![(Math::Int8(Int8Act::Block32), "mmq")]
    );
    assert!(r.prefill.untagged.is_empty() && r.decode.untagged.is_empty());
    assert!(r.inconsistent().next().is_none(), "{r}");
    let op = &r.prefill.ops[&(graph_id(&g), 4)];
    assert_eq!(op.math, vec![(Part::Whole, int8(Q8_PLAIN), "mmq")]);
    assert_eq!(op.rounds, vec![(Rounds::ActInt8(Q8_PLAIN), "quant_q8")]);
    assert_eq!(r.decode.attention, vec![Math::F32]);
    assert_eq!(r.decode.ops[&(graph_id(&g), 9)].name, "Attention");
    assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
    assert!(r.decode.linear.is_empty());
}

/// One forward of `g` that opens op 0 and files one dispatch of `kernel` under it, counted
/// as run.
fn recorded_forward(log: &PrecisionLog, g: &Graph, lin: &Op, kernel: &'static str) {
    log.begin_forward(g);
    log.begin_op(g, 0, lin);
    run(log, Mark::Math(F32_LINEAR), kernel, &[X], &[Y]);
    log.end_op();
    log.forwards_ran(1);
}

/// Each execute of a graph in a phase takes the next number, recorded or replayed, and the
/// report counts them and names the replayed ones.
#[test]
fn forwards_are_numbered_per_graph_and_phase() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    recorded_forward(&log, &g, &lin, "a");
    recorded_forward(&log, &g, &lin, "b");
    // A replay opens no op.
    log.begin_forward(&g);
    log.forwards_ran(1);
    recorded_forward(&log, &g, &lin, "c");
    assert_eq!(
        log.forward_tags(),
        vec![
            (0, Phase::Prefill, 0, "a"),
            (1, Phase::Prefill, 0, "b"),
            (3, Phase::Prefill, 0, "c"),
        ]
    );
    let r = log.report();
    assert_eq!(
        r.prefill.graph_forwards[&graph_id(&g)],
        GraphForwards {
            run: 4,
            replayed: vec![2],
        }
    );
    assert!(r.decode.graph_forwards.is_empty(), "{r}");
}

/// A chain of `n` steps counts `n` forwards: when it made its recording the first filed it
/// and the rest replayed it; otherwise all of them replayed.
#[test]
fn a_chain_counts_every_step_it_ran() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_forward(&g);
    log.begin_op(&g, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "a", &[X], &[Y]);
    log.end_op();
    log.forwards_ran(3);
    log.begin_forward(&g);
    log.forwards_ran(2);
    recorded_forward(&log, &g, &lin, "b");
    assert_eq!(
        log.forward_tags(),
        vec![(0, Phase::Decode, 0, "a"), (5, Phase::Decode, 0, "b")]
    );
    assert_eq!(
        log.report().decode.graph_forwards[&graph_id(&g)],
        GraphForwards {
            run: 6,
            replayed: vec![1, 2, 3, 4],
        }
    );
}

/// A chain that declined runs nothing and counts nothing: the execute that runs its forward
/// instead takes its number.
#[test]
fn a_declined_chain_counts_no_forward() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_forward(&g);
    recorded_forward(&log, &g, &lin, "a");
    assert_eq!(log.forward_tags(), vec![(0, Phase::Decode, 0, "a")]);
    assert_eq!(
        log.report().decode.graph_forwards[&graph_id(&g)],
        GraphForwards {
            run: 1,
            replayed: vec![],
        }
    );
}

/// A chain that made its recording and then declined leaves its forward open; the execute
/// that runs that forward in its place replays the recording, and the forward still counts
/// as the one that filed it, not as a replay.
#[test]
fn a_forward_recorded_by_a_declined_chain_is_not_a_replay() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_forward(&g);
    log.begin_op(&g, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "a", &[X], &[Y]);
    log.end_op();
    // Declined: nothing counted. The execute replays what the chain recorded.
    log.begin_forward(&g);
    log.forwards_ran(1);
    log.begin_forward(&g);
    log.forwards_ran(1);
    assert_eq!(log.forward_tags(), vec![(0, Phase::Decode, 0, "a")]);
    assert_eq!(
        log.report().decode.graph_forwards[&graph_id(&g)],
        GraphForwards {
            run: 2,
            replayed: vec![1],
        }
    );
}

/// An op of another graph than the open forward's, or filed after the phase changed, files
/// as forward 0 and marks the open forward as no recording.
#[test]
fn an_op_of_another_graph_or_phase_files_as_forward_0() {
    let (g, lin, _) = graph();
    let mut other = g.clone();
    other.push(lin.clone());
    assert_ne!(graph_id(&g), graph_id(&other));
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    recorded_forward(&log, &g, &lin, "a");
    log.begin_forward(&g);
    log.begin_op(&other, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "other_graph", &[X], &[Y]);
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "other_phase", &[X], &[Y]);
    log.end_op();
    log.forwards_ran(1);
    assert_eq!(
        log.forward_tags(),
        vec![
            (0, Phase::Prefill, 0, "a"),
            (0, Phase::Prefill, 0, "other_graph"),
            (0, Phase::Decode, 0, "other_phase"),
        ]
    );
    assert_eq!(
        log.report().prefill.graph_forwards[&graph_id(&g)],
        GraphForwards {
            run: 2,
            replayed: vec![1],
        }
    );
}

/// An unmarked dispatch is untagged even beside a tagged one in the same op, and an op with
/// only neutral dispatches is untagged as a whole.
#[test]
fn an_unmarked_dispatch_is_untagged_beside_a_tagged_one() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 0, &lin);
    run(&log, Mark::Math(F32_LINEAR), "router", &[X], &[Y]);
    log.dispatched("expert_gemm", &[X, Y], 1);
    log.begin_op(&g, 1, &lin);
    run(&log, Mark::Neutral, "quant_only", &[X], &[Y]);
    log.end_op();
    let r = log.report();
    assert_eq!(r.decode.linear, vec![Math::F32]);
    assert_eq!(
        r.decode.untagged,
        vec![
            (OpRole::Linear, "Linear", None),
            (OpRole::Linear, "Linear", Some("expert_gemm")),
        ]
    );
}

/// A mark set and not taken before the op closes is dropped: the next op's first dispatch is
/// untagged, not filed under it.
#[test]
fn a_pending_mark_is_cleared_at_an_op_boundary() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    log.mark_next(Mark::Math(int8(Q8_PLAIN)));
    log.begin_op(&g, 1, &lin);
    assert_eq!(log.pending(), None);
    log.dispatched("gemv", &[X, Y], 1);
    log.end_op();
    let r = log.report();
    assert!(r.prefill.linear.is_empty(), "{}", r.prefill);
    assert!(
        r.prefill
            .untagged
            .contains(&(OpRole::Linear, "Linear", Some("gemv")))
    );
}

/// The planted mis-tag: an int8 GEMM declared with the plain quantizer that reads codes the
/// outlier quantizer wrote is inconsistent, and so is one that reads no quantizer's codes;
/// declared as what wrote its input it is not. The rounding a buffer carries is its last
/// writer's, across ops: a later write that rounds nothing clears it.
#[test]
fn a_gemm_declared_with_another_quantizer_than_wrote_its_input_is_inconsistent() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 3, &lin);
    log.set_part(Part::ExpertsGateUp);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_OUTLIER)),
        "quant_q8_hi",
        &[X],
        &[QA],
    );
    run(&log, Mark::Math(int8(Q8_OUTLIER)), "mmq_hi", &[QA], &[Y]);
    assert!(log.report().inconsistent().next().is_none());
    // The same codes, read by a GEMM of another op declared with the plain quantizer.
    log.begin_op(&g, 4, &lin);
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
    // An f32 GEMV reading int8 codes.
    run(&log, Mark::Math(F32_LINEAR), "gemv", &[QA], &[Y]);
    // `qa` rewritten by a dispatch that rounds nothing: an int8 GEMM reading it has no
    // quantizer behind it.
    run(&log, Mark::Neutral, "copy", &[X], &[QA]);
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq_stale", &[QA], &[Y]);
    // A freed or host-written buffer forgets its writer: the codes are gone.
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "quant_q8",
        &[X],
        &[QA],
    );
    log.forget(QA);
    run(
        &log,
        Mark::Math(int8(Q8_PLAIN)),
        "mmq_forgotten",
        &[QA],
        &[Y],
    );
    // The fused GEMV quantizes its own input and reads none.
    run(&log, Mark::Math(INT8_FUSED), "mmv_fuseq", &[X], &[Y]);
    log.end_op();
    let r = log.report();
    let bad = |kernel, declared, read| Inconsistent {
        phase: Phase::Prefill,
        op: "Linear",
        graph: graph_id(&g),
        index: 4,
        kernel,
        declared,
        read,
        weight: None,
    };
    assert_eq!(
        r.prefill.inconsistent,
        vec![
            bad("gemv", F32_LINEAR, Some(Rounds::ActInt8(Q8_OUTLIER))),
            bad("mmq", int8(Q8_PLAIN), Some(Rounds::ActInt8(Q8_OUTLIER))),
            bad("mmq_forgotten", int8(Q8_PLAIN), None),
            bad("mmq_stale", int8(Q8_PLAIN), None),
        ]
    );
    assert_eq!(
        r.prefill.ops[&(graph_id(&g), 3)].math,
        vec![(Part::ExpertsGateUp, int8(Q8_OUTLIER), "mmq_hi")]
    );
    assert!(r.to_string().contains("INCONSISTENT"), "{r}");
}

/// A fused producer writes its f32 result and, after it, the int8 codes, scales and sums of it:
/// only the latter are int8, so an f32 GEMV reading the result is consistent and so is the int8
/// GEMM reading the codes.
#[test]
fn a_fused_producers_full_precision_output_is_not_recorded_as_rounded() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    run_fused(&log);
    run(&log, Mark::Math(F32_LINEAR), "gemv", &[Y], &[OUT]);
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[OUT]);
    let r = log.report();
    assert!(r.prefill.inconsistent.is_empty(), "{r}");
    assert_eq!(log.written(Y), None);
    assert_eq!(log.written(QA), Some(Rounds::ActInt8(Q8_PLAIN)));
}

/// An int8 GEMM that reads a fused producer's f32 result has no quantizer's codes to read.
#[test]
fn an_int8_gemm_reading_a_fused_producers_full_precision_output_is_inconsistent() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    run_fused(&log);
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[Y], &[OUT]);
    assert_eq!(
        log.report().prefill.inconsistent,
        vec![Inconsistent {
            phase: Phase::Prefill,
            op: "Linear",
            graph: graph_id(&g),
            index: 0,
            kernel: "mmq",
            declared: int8(Q8_PLAIN),
            read: None,
            weight: None,
        }]
    );
}

/// A rounding mark that does not name every buffer its dispatch writes is refused, so a kernel
/// with several outputs cannot mark them all by saying nothing.
#[test]
#[should_panic(expected = "rmsnorm_q8: its rounding mark names Outputs { full: 0, rounded: 1 }")]
fn a_one_output_rounding_mark_on_several_outputs_is_refused() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "rmsnorm_q8",
        &[X],
        &[Y, QA],
    );
}

/// The parts of an op file their own precisions, so a router in f32 beside int8 experts is no
/// conflict, while two precisions in one part are. The part resets when the next op opens.
#[test]
fn parts_separate_an_ops_precisions() {
    let (g, lin, _) = graph();
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_op(&g, 2, &lin);
    log.set_part(Part::Router);
    run(&log, Mark::Math(F32_LINEAR), "router", &[X], &[Y]);
    log.set_part(Part::ExpertsGateUp);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "quant_q8",
        &[X],
        &[QA],
    );
    run(&log, Mark::Math(int8(Q8_PLAIN)), "mmq", &[QA], &[Y]);
    log.begin_op(&g, 5, &lin);
    run(&log, Mark::Math(F32_LINEAR), "gemv", &[X], &[Y]);
    run(
        &log,
        Mark::Math(f16_operand(DType::Q4K)),
        "coopmat",
        &[X],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    assert_eq!(
        r.decode.conflicts,
        vec![(graph_id(&g), 5, Part::Whole)],
        "{r}"
    );
    assert_eq!(r.decode.ops[&(graph_id(&g), 5)].math.len(), 2);
}

/// `Weight::F32` exempts a dispatch from `PhaseMath::mixed`, so the log holds it to the weight
/// the graph declares for the part it runs in: over a non-F32 weight it is inconsistent, naming
/// that weight's type; over an F32 one, or as `Weight::Widened` over a quantized one, it is
/// not.
#[test]
fn an_f32_weight_declared_over_a_non_f32_weight_is_inconsistent() {
    let (g, lin_q4k, _) = graph();
    let Op::Linear { x, dst, .. } = lin_q4k else {
        unreachable!()
    };
    let mut g = g;
    let w_f32 = g.internal(TensorDesc::new(vec![64], DType::F32));
    let lin_f32 = Op::Linear {
        x,
        weight: w_f32,
        dst,
        m: 1,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    };
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(&g, 0, &lin_q4k);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "f32_on_q4k",
        &[X],
        &[Y],
    );
    run(&log, Mark::Math(F32_LINEAR), "native_q4k", &[X], &[Y]);
    log.begin_op(&g, 1, &lin_f32);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "native_gemv_f32_v4",
        &[X],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    assert_eq!(
        r.prefill.inconsistent,
        vec![Inconsistent {
            phase: Phase::Prefill,
            op: "Linear",
            graph: graph_id(&g),
            index: 0,
            kernel: "f32_on_q4k",
            declared: F32_WEIGHT_LINEAR,
            read: None,
            weight: Some(DType::Q4K),
        }],
        "{r}"
    );
}

/// The ops of the router cases: a dense F32 `Op::Linear`, a standalone `Op::MoeRoute` with an F32
/// router, and an `Op::MoeFfn` with an F32 router over Q4_K expert banks.
struct RouterOps {
    g: Graph,
    lin: Op,
    route: Op,
    moe: Op,
    w_f32: TensorId,
    w_q4k: TensorId,
}

fn router_ops() -> RouterOps {
    use infr_core::graph::MoeGating;
    let mut g = Graph::new();
    let t = |g: &mut Graph, dt| g.internal(TensorDesc::new(vec![64], dt));
    let (x, y) = (t(&mut g, DType::F32), t(&mut g, DType::F32));
    let (w_f32, w_q4k) = (t(&mut g, DType::F32), t(&mut g, DType::Q4K));
    let lin = Op::Linear {
        x,
        weight: w_f32,
        dst: y,
        m: 1,
        in_f: 64,
        out_f: 1,
        w_off: 0,
    };
    let route = Op::MoeRoute {
        router_x: x,
        router: w_f32,
        exp_probs_b: None,
        router_b: None,
        dst_ids: y,
        dst_scores: None,
        ne: 64,
        n_expert: 4,
        n_used: 2,
        gating: MoeGating::Softmax,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    };
    let moe = Op::MoeFfn {
        x,
        router_x: x,
        router: w_f32,
        gate_exps: w_q4k,
        up_exps: w_q4k,
        down_exps: w_q4k,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: 64,
        n_expert: 4,
        n_used: 2,
        n_ff_exp: 64,
        scale: 1.0,
        act: infr_core::Activation::Silu,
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
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    };
    RouterOps {
        g,
        lin,
        route,
        moe,
        w_f32,
        w_q4k,
    }
}

/// An int8-expert phase with f32 router (`MoeRoute` + `MoeFfn` Part::Router) -> NOT mixed. Then a
/// dense `Op::Linear` in the same log.
fn check_router_exempt_then_dense_linear(ops: &RouterOps) {
    let RouterOps {
        g, lin, route, moe, ..
    } = ops;
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(g, 0, route);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "native_gemv_f32_mrow8_v4",
        &[X],
        &[Y],
    );
    run(&log, Mark::Neutral, "moe_topk", &[Y], &[Y]);
    log.begin_op(g, 1, moe);
    log.set_part(Part::Router);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "native_gemv_f32_mrow8_v4",
        &[X],
        &[Y],
    );
    log.set_part(Part::ExpertsGateUp);
    run(&log, Mark::Neutral, "moe_topk", &[Y], &[Y]);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "quant_q8",
        &[X],
        &[QA],
    );
    run(
        &log,
        Mark::Math(int8(Q8_PLAIN)),
        "native_gemm_mmq_q4k_xp",
        &[QA],
        &[Y],
    );
    log.set_part(Part::ExpertsDown);
    run(
        &log,
        Mark::Math(int8(Q8_PLAIN)),
        "native_gemm_mmq_q4k_xp",
        &[QA],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    assert!(!r.prefill.mixed(), "{r}");
    assert_eq!(r.prefill.linear, vec![Math::Int8(Int8Act::Block32)]);
    assert_eq!(r.prefill.router, vec![Math::F32]);
    assert!(r.prefill.conflicts.is_empty(), "{r}");
    assert!(r.prefill.untagged.is_empty(), "{r}");
    assert!(r.prefill.inconsistent.is_empty(), "{r}");
    for t in log.tags() {
        crate::precision_table::check_tag(&t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }

    // Then adding a dense f32 `Op::Linear` over its F32-stored weight on the EXACT SAME
    // `native_gemv_f32_mrow8_v4` kernel -> not a router, but exempt as an F32-stored Linear.
    log.begin_op(g, 2, lin);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "native_gemv_f32_mrow8_v4",
        &[X],
        &[Y],
    );
    log.end_op();
    let r_dense = log.report();
    assert!(!r_dense.prefill.mixed(), "{r_dense}");
    assert_eq!(r_dense.prefill.f32_weight, vec!["native_gemv_f32_mrow8_v4"]);
    assert!(r_dense.prefill.conflicts.is_empty(), "{r_dense}");
    for t in log.tags() {
        crate::precision_table::check_tag(&t).unwrap_or_else(|e| panic!("{t:?}: {e}"));
    }
}

/// A router on a non-router kernel -> not the exempt router: over an F32-stored weight
/// (`native_gemm_fma_f32`) it is exempt as an F32-stored Linear, over a widened one
/// (`native_q8_0`) it mixes.
fn check_non_router_kernel(ops: &RouterOps) {
    let RouterOps { g, moe, .. } = ops;
    for (kernel, prec, mixed) in [
        ("native_gemm_fma_f32", F32_WEIGHT_LINEAR, false),
        ("native_q8_0", F32_LINEAR, true),
    ] {
        let log = PrecisionLog::default();
        log.enable();
        log.set_phase(Phase::Prefill);
        log.begin_op(g, 0, moe);
        log.set_part(Part::Router);
        run(&log, Mark::Math(prec), kernel, &[X], &[Y]);
        log.set_part(Part::ExpertsGateUp);
        run(
            &log,
            Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
            "quant_q8",
            &[X],
            &[QA],
        );
        run(
            &log,
            Mark::Math(int8(Q8_PLAIN)),
            "native_gemm_mmq_q4k_xp",
            &[QA],
            &[Y],
        );
        log.end_op();
        let r = log.report();
        assert_eq!(r.prefill.mixed(), mixed, "{kernel}: {r}");
        assert!(r.prefill.router.is_empty(), "{kernel}: {r}");
        assert!(r.prefill.inconsistent.is_empty(), "{kernel}: {r}");
    }
}

/// A router declared int8 -> CONFLICTS (and fails `check_tag`).
fn check_int8_router_conflicts(ops: &RouterOps) {
    let RouterOps { g, moe, .. } = ops;
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Decode);
    log.begin_op(g, 0, moe);
    log.set_part(Part::Router);
    run(
        &log,
        Mark::Rounds(Rounds::ActInt8(Q8_PLAIN)),
        "quant_q8",
        &[X],
        &[QA],
    );
    run(
        &log,
        Mark::Math(int8(Q8_PLAIN)),
        "native_mmv_mrow_q4k",
        &[QA],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    assert_eq!(
        r.decode.conflicts,
        vec![(graph_id(g), 0, Part::Router)],
        "{r}"
    );
    assert!(
        log.tags()
            .iter()
            .any(|t| t.role == OpRole::Router && crate::precision_table::check_tag(t).is_err())
    );
}

/// `Weight::F32` is held to each part's own weight: over the F32 router it agrees, over
/// the Q4_K expert banks it is inconsistent.
fn check_f32_weight_per_part(ops: &RouterOps) {
    let RouterOps { g, moe, .. } = ops;
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(g, 0, moe);
    log.set_part(Part::Router);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "native_gemv_f32_v4",
        &[X],
        &[Y],
    );
    log.set_part(Part::ExpertsGateUp);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "f32_on_q4k",
        &[X],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    let flagged: Vec<_> = r
        .prefill
        .inconsistent
        .iter()
        .map(|i| (i.kernel, i.weight))
        .collect();
    assert_eq!(flagged, vec![("f32_on_q4k", Some(DType::Q4K))], "{r}");
}

/// The down bank is checked on its own: F32 gate and up banks beside a Q4_K down bank
/// pass `Weight::F32` in `ExpertsGateUp` and flag it in `ExpertsDown`.
fn check_f32_weight_on_the_down_bank(ops: &RouterOps) {
    let RouterOps { g, moe, w_f32, .. } = ops;
    let mut moe_q4k_down = moe.clone();
    if let Op::MoeFfn {
        gate_exps, up_exps, ..
    } = &mut moe_q4k_down
    {
        (*gate_exps, *up_exps) = (*w_f32, *w_f32);
    }
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(g, 0, &moe_q4k_down);
    log.set_part(Part::ExpertsGateUp);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "gate_up_f32",
        &[X],
        &[Y],
    );
    log.set_part(Part::ExpertsDown);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "down_on_q4k",
        &[X],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    let flagged: Vec<_> = r
        .prefill
        .inconsistent
        .iter()
        .map(|i| (i.kernel, i.weight))
        .collect();
    assert_eq!(flagged, vec![("down_on_q4k", Some(DType::Q4K))], "{r}");
}

/// A standalone `Op::MoeRoute` files under `Part::Whole`: `Weight::F32` over a Q4_K
/// router weight is flagged there.
fn check_f32_weight_on_a_standalone_route(ops: &RouterOps) {
    let RouterOps {
        g, route, w_q4k, ..
    } = ops;
    let mut route_q4k = route.clone();
    if let Op::MoeRoute { router, .. } = &mut route_q4k {
        *router = *w_q4k;
    }
    let log = PrecisionLog::default();
    log.enable();
    log.set_phase(Phase::Prefill);
    log.begin_op(g, 0, &route_q4k);
    run(
        &log,
        Mark::Math(F32_WEIGHT_LINEAR),
        "route_on_q4k",
        &[X],
        &[Y],
    );
    log.end_op();
    let r = log.report();
    let flagged: Vec<_> = r
        .prefill
        .inconsistent
        .iter()
        .map(|i| (i.kernel, i.weight))
        .collect();
    assert_eq!(flagged, vec![("route_on_q4k", Some(DType::Q4K))], "{r}");
}

/// Through `PrecisionLog` + real `precision_table::TABLE` stems:
/// - An int8-expert phase (`Op::MoeFfn` experts + `Op::MoeRoute` / `Part::Router`) with an
///   f32 router (`native_gemv_f32_v4`, `native_gemv_f32_mo`) is NOT mixed.
/// - A dense f32 `Op::Linear` running the exact same `native_gemv_f32_v4` kernel in an int8 phase
///   is not the router (`OpRole::Linear != OpRole::Router`), but its weight is stored F32, so
///   it is exempt as an F32-stored Linear and the phase is not mixed.
/// - A router running on a non-router f32 kernel (`native_gemm_fma_f32`) is not the router but
///   is exempt as an F32-stored Linear; one on a widened-weight kernel (`native_q8_0`) mixes.
/// - A router declared int8 conflicts.
#[test]
fn precision_log_applies_table_router_exemption_and_flags_int8_router_conflict() {
    let ops = router_ops();
    check_router_exempt_then_dense_linear(&ops);
    check_non_router_kernel(&ops);
    check_int8_router_conflicts(&ops);
    check_f32_weight_per_part(&ops);
    check_f32_weight_on_the_down_bank(&ops);
    check_f32_weight_on_a_standalone_route(&ops);
}

/// The recorder's code, each file with its path under `src/`: `recorder.rs`, whose test modules
/// live in `_tests` files and directories, then every file of the `recorder/` submodules that
/// holds code (not the `_tests` ones), so a dispatch added in one of them is read by the scans
/// below as one in `recorder.rs` is. Every method head in them parses through [`method_head`].
fn recorder_source_files() -> Vec<(String, String)> {
    let mut all = vec![(
        "recorder.rs".to_string(),
        include_str!("recorder.rs").to_string(),
    )];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/recorder");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("the recorder submodule directory")
        .map(|e| e.expect("a submodule entry").path())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "rs")
                && !p.file_stem().unwrap().to_string_lossy().ends_with("_tests")
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no recorder submodule read");
    for f in files {
        let name = format!("recorder/{}", f.file_name().unwrap().to_string_lossy());
        let body = std::fs::read_to_string(&f).expect("a readable submodule");
        all.push((name, body));
    }
    for (file, body) in &all {
        for line in body.lines() {
            let code = line.split("//").next().unwrap_or("");
            assert!(
                !looks_like_method_head(code) || method_head(code).is_some(),
                "{file}: `{code}` is a method head `method_head` does not parse, so the scans \
                 would fold its lines into the method above it"
            );
        }
    }
    all
}

/// The name of the method a recorder source line declares, for the head forms the recorder
/// uses: four spaces of indent, then `pub(crate)`, `pub(super)`, `pub` or no visibility, then
/// `fn` or `unsafe fn`. `code` is the line without its comment.
fn method_head(code: &str) -> Option<&str> {
    let rest = code.strip_prefix("    ")?;
    let rest = ["pub(crate) ", "pub(super) ", "pub "]
        .iter()
        .find_map(|vis| rest.strip_prefix(vis))
        .unwrap_or(rest);
    let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
    rest.strip_prefix("fn ")?.split(['(', '<']).next()
}

/// Whether `code` matches `^    (pub(\(\w+\))? )?(const )?(unsafe )?fn `: the method head forms
/// that regex covers, wider than the ones [`method_head`] parses, so a new one of them fails the
/// check in `recorder_source_files` instead of being read as a body line. It does not cover
/// `async fn`, `extern "C" fn` or `pub(in path) fn`, which the recorder does not use.
fn looks_like_method_head(code: &str) -> bool {
    let Some(mut rest) = code.strip_prefix("    ") else {
        return false;
    };
    if let Some(after) = rest.strip_prefix("pub") {
        rest = match after.strip_prefix('(') {
            Some(inner) => match inner.split_once(')') {
                Some((vis, tail))
                    if !vis.is_empty() && vis.chars().all(|c| c.is_alphanumeric() || c == '_') =>
                {
                    match tail.strip_prefix(' ') {
                        Some(t) => t,
                        None => return false,
                    }
                }
                _ => return false,
            },
            None => match after.strip_prefix(' ') {
                Some(t) => t,
                None => return false,
            },
        };
    }
    let rest = rest.strip_prefix("const ").unwrap_or(rest);
    let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
    rest.starts_with("fn ")
}

#[test]
fn method_heads_are_read_at_one_indent_in_the_forms_the_recorder_uses() {
    for (line, name) in [
        ("    fn a(", "a"),
        ("    pub fn b(&self)", "b"),
        ("    pub(crate) fn c<'a>(", "c"),
        ("    pub(super) fn d(", "d"),
        ("    pub unsafe fn e(", "e"),
        ("    unsafe fn f<'a>(", "f"),
        ("    pub(super) unsafe fn g(", "g"),
    ] {
        assert!(looks_like_method_head(line), "`{line}` is a method head");
        assert_eq!(method_head(line), Some(name), "`{line}`");
    }
    // The wider forms are recognised as heads, and `method_head` does not parse them: that gap
    // is what makes `recorder_source_files` fail on one.
    for line in ["    const fn a(", "    pub(super) const unsafe fn a("] {
        assert!(looks_like_method_head(line), "`{line}` is a method head");
        assert_eq!(method_head(line), None, "`{line}`");
    }
    for line in [
        "        fn nested(",
        "    // fn commented(",
        "    let x = f(",
        "fn top(",
    ] {
        assert!(
            !looks_like_method_head(line),
            "`{line}` is not a method head"
        );
        assert_eq!(method_head(line), None, "`{line}`");
    }
}

/// What every shader that writes narrower than f32 stores, and where the recorder declares
/// it: a kernel of arithmetic whose stores are part of its precision, the kernel names after
/// which a dispatch rounds, or the recorder methods all of whose dispatches round.
enum Narrow {
    Math,
    Kernel(&'static str),
    Methods(&'static [&'static str]),
    /// Stores f16 that is the format's own definition, bit-exact with the host: the dispatch
    /// is declared neutral, and the consuming GEMM declares `Weight::F16 { exact: true }`.
    Exact,
}

const NARROW: &[(&str, Narrow)] = &[
    ("add_rmsnorm", Narrow::Methods(&["add_rmsnorm_q8"])),
    (
        "attn_combine",
        Narrow::Methods(&["attn_combine_q8", "attn_combine_live_q8"]),
    ),
    ("attn_qk", Narrow::Math),
    ("attn_qk_warp", Narrow::Math),
    ("attn_softmax", Narrow::Kernel("attn_softmax")),
    ("conv1d_silu", Narrow::Methods(&["shortconv_q8"])),
    ("conv1d_silu_par", Narrow::Methods(&["shortconv_par_q8_at"])),
    ("deltanet", Narrow::Methods(&["deltanet_q8"])),
    (
        "deltanet_chunked",
        Narrow::Methods(&["deltanet_chunked_q8"]),
    ),
    (
        "deltanet_decode",
        Narrow::Methods(&["deltanet_decode_q8", "deltanet_decode_strided_q8"]),
    ),
    (
        "deltanet_scan",
        Narrow::Methods(&["deltanet_chunked_split_q8"]),
    ),
    ("deltanet_seq", Narrow::Methods(&["deltanet_seq_split_q8"])),
    (
        "deltanet_strided",
        Narrow::Methods(&["deltanet_strided_q8"]),
    ),
    ("dequant_kv_f16", Narrow::Methods(&["dequant_kv_f16"])),
    ("dequant_q8_f16", Narrow::Methods(&["dequant_q8_f16"])),
    ("dequant_turbo_f16", Narrow::Methods(&["dequant_turbo_f16"])),
    ("embed_transpose", Narrow::Methods(&["embed_transpose"])),
    ("exl3_dequant", Narrow::Exact),
    ("head_gate", Narrow::Methods(&["head_gate_q8"])),
    ("gelu", Narrow::Methods(&["gelu_q8", "gelu_erf_q8"])),
    ("relu_squared", Narrow::Methods(&["relu_squared_q8"])),
    ("xielu", Narrow::Methods(&["xielu_q8"])),
    ("indexer_kv_write", Narrow::Methods(&["indexer_kv_write"])),
    (
        "mla_kv_norm_rope_write",
        Narrow::Methods(&["mla_kv_norm_rope_write"]),
    ),
    // Its `-DWIDE_READS` build packs the activations it stages for the f16 multiply.
    ("native_gemm_warp_f16", Narrow::Math),
    (
        "qk_norm_rope",
        Narrow::Methods(&[
            "qk_norm_rope",
            "qk_norm_rope_at",
            "qk_norm_rope_dyn",
            "qk_norm_rope_dyn_at",
            "qk_norm_rope_q8_at",
            "qk_norm_rope_q8_dyn_at",
        ]),
    ),
    (
        "qk_norm_rope_interleaved",
        Narrow::Methods(&[
            "qk_norm_rope_interleaved",
            "qk_norm_rope_interleaved_at",
            "qk_norm_rope_interleaved_dyn",
            "qk_norm_rope_interleaved_dyn_at",
        ]),
    ),
    ("hadamard", Narrow::Methods(&["hadamard_q8"])),
    ("mul_sigmoid", Narrow::Methods(&["mul_sigmoid_q8"])),
    ("quant_f8_row", Narrow::Methods(&["quant_f8_row"])),
    ("quant_kv", Narrow::Methods(&["quant_kv", "quant_kv_dyn"])),
    (
        "quant_q8",
        Narrow::Methods(&["quant_q8_with", "quant_q8_lo", "quant_q8_gather_with"]),
    ),
    ("quant_q8_row", Narrow::Methods(&["quant_q8_row"])),
    ("quant_turbo", Narrow::Methods(&["quant_turbo"])),
    (
        "repack_q8_to_f8",
        Narrow::Methods(&["repack_q8_to_f8", "repack_q8_to_f8_at"]),
    ),
    (
        "rmsnorm",
        Narrow::Methods(&[
            "rmsnorm_f16",
            "rmsnorm_q8",
            "rmsnorm_gate_q8",
            "rmsnorm_kv_f16_at",
            "rmsnorm_kv_f16_dyn_at",
            "rmsnorm_kv_q8_at",
            "rmsnorm_kv_q8_dyn_at",
        ]),
    ),
    (
        "rope",
        Narrow::Methods(&[
            "rope_f16",
            "rope_f16_at",
            "rope_f16_dyn",
            "rope_f16_dyn_at",
            "rope_f16_q8_at",
            "rope_f16_q8_dyn_at",
            "rope_f16_l2norm_at",
            "rope_f16_l2norm_dyn_at",
            "rope_f16_l2norm_q8_at",
            "rope_f16_l2norm_q8_dyn_at",
            "rope_f16_addressed",
            "rope_f16_addressed_at",
            "rope_f16_addressed_dyn",
        ]),
    ),
    (
        "cast_half",
        Narrow::Methods(&["cast_f32_to_f16", "cast_f32_to_bf16"]),
    ),
    ("silu_mul", Narrow::Methods(&["gated_mul_q8"])),
    ("silu_mul_fused", Narrow::Methods(&["gated_mul_fused_q8"])),
    (
        "store_f16",
        Narrow::Methods(&[
            "store_f16_cast",
            "store_f16_off_at",
            "store_f16_dyn",
            "store_f16_dyn_at",
            "store_f16_addressed",
            "store_f16_addressed_at",
            "store_f16_addressed_dyn",
        ]),
    ),
    (
        "store_kv_dense",
        Narrow::Methods(&["store_kv_dense", "store_kv_dense_dyn"]),
    ),
    (
        "store_q8",
        Narrow::Methods(&[
            "store_q8",
            "store_q8_dyn",
            "store_q8_addressed",
            "store_q8_addressed_dyn",
        ]),
    ),
];

/// `src` (a shader with its comments) writes something narrower than f32: a writable buffer
/// of a 16- or 8-bit type, a KV store of one, or an f16 pair packed into a word
/// (`packHalf2x16`, or a call of a shader's own `f16_pair_store`).
fn writes_narrow(src: &str) -> bool {
    const TYPES: &[&str] = &[
        "float16_t",
        "f16vec",
        "int8_t",
        "i8vec",
        "uint8_t",
        "u8vec",
        "bfloat16_t",
        "bf16vec",
        "floate4m3_t",
        "floate5m2_t",
    ];
    src.lines().any(|line| {
        let code = line.split("//").next().unwrap_or("");
        let buffer = code.trim_start().starts_with("layout(")
            && code.contains(" buffer ")
            && !code.contains("readonly")
            && code.split_once('{').is_some_and(|(_, rest)| {
                let ty = rest.trim_start();
                TYPES.iter().any(|t| ty.starts_with(t))
            });
        let packed = code
            .match_indices("packHalf2x16(")
            .any(|(at, _)| !code[..at].ends_with("un"));
        // A shader that rounds to f16 in integer arithmetic and packs the bits itself (no
        // `packHalf2x16`, and a plain `uint` buffer) stores through `f16_pair_store(`.
        let own_pack = code.contains("f16_pair_store(");
        buffer
            || packed
            || own_pack
            || ["kv_store_half(", "kv_store_u16(", "kv_store_byte("]
                .iter()
                .any(|s| code.contains(s))
    })
}

/// Every shader that writes narrower than f32 is in [`NARROW`], and every entry still does:
/// a new rounding store cannot land without the recorder saying where it is declared. Read
/// off the shader sources, since no device runs every kernel.
#[test]
fn every_narrow_store_is_declared() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut narrow = Vec::new();
    let mut read = 0usize;
    for e in std::fs::read_dir(&dir).expect("the shader directory") {
        let path = e.expect("a shader entry").path();
        if path.extension().is_some_and(|x| x == "comp") {
            read += 1;
            let src = std::fs::read_to_string(&path).expect("a readable shader");
            if writes_narrow(&src) {
                let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
                narrow.push(stem);
            }
        }
    }
    assert!(
        read >= 150,
        "only {read} shaders read: the scan reads nothing"
    );
    narrow.sort();
    let mut listed: Vec<String> = NARROW.iter().map(|(s, _)| s.to_string()).collect();
    listed.sort();
    assert_eq!(
        narrow, listed,
        "the shaders that write narrower than f32 (left) are not the ones `NARROW` declares \
         (right)"
    );
}

/// The shaders that decode a quantized KV cache and round it to f16 before their arithmetic
/// (in registers, `mlround`, or in their `-DDEQUANT` staging), with the `kernels/` builders of
/// those builds.
const KV_F16_INLINE: &[(&str, &[&str])] = &[
    ("attn_flash_own", &["attn_flash_own_hd256_deq_spv"]),
    ("attn_flash_partial", &["attn_flash_partial_deq_spv"]),
    ("attn_flash_warp", &["attn_flash_warp_deq_spv"]),
    (
        "attn_partial",
        &["attn_partial_ml_kernel", "attn_partial_dynac_ml_kernel"],
    ),
];

/// `src` (a shader) decodes a quantized KV cache and rounds it to f16 before using it.
fn rounds_decoded_kv(src: &str) -> bool {
    src.contains("mlround(") || (src.contains("defined(DEQUANT)") && src.contains("= float16_t("))
}

/// `args` split at the commas outside every bracket, each part trimmed; a trailing comma adds
/// none.
fn top_level_args(args: &str) -> Vec<&str> {
    let (mut depth, mut start, mut parts) = (0i32, 0, Vec::new());
    for (i, c) in args.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(args[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(args[start..].trim());
    parts.retain(|p| !p.is_empty());
    parts
}

/// The arguments of the first call in `code`, from its `(` to the matching `)`.
fn call_args(code: &str) -> Vec<&str> {
    let open = code.find('(').expect("a call");
    let mut depth = 0i32;
    for (i, c) in code[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return top_level_args(&code[open + 1..open + i]);
        }
    }
    panic!("an unclosed call: {code}");
}

/// How many outputs the rounding mark that `code` begins with names, where its source says so as
/// literals or as [`Outputs::RESULT_THEN_Q8`].
fn marked_outputs(code: &str) -> Option<usize> {
    if code.starts_with("self.rounds(") {
        return Some(1);
    }
    let outputs = *call_args(code).get(1)?;
    if outputs == "Outputs::RESULT_THEN_Q8" {
        let o = Outputs::RESULT_THEN_Q8;
        return Some(o.full + o.rounded);
    }
    if outputs == "Outputs::RESULT_THEN_Q8_LO" {
        let o = Outputs::RESULT_THEN_Q8_LO;
        return Some(o.full + o.rounded);
    }
    let fields = outputs.strip_prefix("Outputs {")?.strip_suffix('}')?;
    let field = |f: &str, name: &str| f.strip_prefix(name)?.trim().parse::<usize>().ok();
    match *top_level_args(fields).as_slice() {
        [full, rounded] => Some(field(full, "full:")? + field(rounded, "rounded:")?),
        _ => None,
    }
}

/// `mark`, one `self.math(..)` line of a method whose code lines are `method`, is
/// `self.math(om::<fn>(k, v))` with `k` and `v` each a [`kv_inline`] call,
/// [`KvRead::F16Inline`], or a name [`bound_once_to_kv_inline`] in `method`.
fn kv_from_inline(mark: &str, method: &[&str]) -> bool {
    let Some(args) = mark
        .trim()
        .strip_prefix("self.math(om::")
        .and_then(|r| r.strip_suffix("));"))
        .and_then(|r| r.split_once('(').map(|(_, a)| a))
    else {
        return false;
    };
    let parts = top_level_args(args);
    parts.len() == 2
        && parts.iter().all(|a| {
            a.starts_with("om::kv_inline(")
                || a.starts_with("kv_inline(")
                || a.ends_with("KvRead::F16Inline")
                || bound_once_to_kv_inline(method, a)
        })
}

/// `name` appears in `method` (its code lines, comments stripped) on exactly one line besides
/// its `self.math(..)` marks, and that line binds it to a [`kv_inline`] call outright
/// (`let <name> = om::kv_inline(..`). Text cannot tell
/// a read from a rebinding (a second `let`, an assignment, a pattern, a closure parameter, a
/// macro), so any other appearance of the name refuses it: the check fails safe.
fn bound_once_to_kv_inline(method: &[&str], name: &str) -> bool {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let names_it = |l: &str| {
        l.match_indices(name).any(|(at, _)| {
            let before = l[..at].chars().next_back();
            let after = l[at + name.len()..].chars().next();
            !before.is_some_and(is_word) && !after.is_some_and(is_word)
        })
    };
    let mut uses = method
        .iter()
        .filter(|l| !l.contains("self.math(") && names_it(l));
    match (uses.next(), uses.next()) {
        (Some(l), None) => l
            .trim()
            .strip_prefix(&format!("let {name} = "))
            .is_some_and(|v| v.starts_with("om::kv_inline(") || v.starts_with("kv_inline(")),
        _ => false,
    }
}

/// The marks [`every_f16_rounding_kv_read_is_declared`] takes and refuses, and the bindings
/// that make a name count as a `kv_inline` result.
#[test]
fn a_kv_read_counts_as_declared_only_from_kv_inline() {
    const LET: &str = "        let kv = om::kv_inline(match stage {";
    let mark = "self.math(om::attn_flash(kv, kv));";
    let ok = |m: &str, method: &[&str]| kv_from_inline(m, method);
    let method = [LET, "        let kv_len = n;", mark];
    assert!(ok(mark, &method), "one binding; `kv_len` is another name");
    assert!(ok(
        "self.math(om::attn_f32(om::kv_inline(kv_ml), om::kv_inline(kv_ml)));",
        &[]
    ));
    assert!(ok(
        "self.math(om::attn_flash(KvRead::F16Inline, kv));",
        &method
    ));
    assert!(!ok("self.math(om::ATTN_FLASH);", &method));
    assert!(!ok(
        "self.math(om::attn_flash(KvRead::Stored, kv));",
        &method
    ));
    assert!(!ok("self.math(om::attn_flash(kv, other));", &method));
    assert!(!ok("self.math(om::attn_flash(kv));", &method));
    // A `self.math_in(..)` line is not read either, so it is refused, even with both KV reads
    // declared.
    assert!(!ok(
        "self.math_in(om::attn_flash(kv, kv), || None);",
        &method
    ));
    // A mark split over lines is not read, so it is refused rather than passed.
    assert!(!ok("self.math(om::attn_flash(", &method));
    // Every other line naming `kv` refuses it, whatever it does.
    for other in [
        "        let kv = KvRead::Stored;",
        "        kv = KvRead::Stored;",
        "        let (kv, n) = (KvRead::Stored, 1);",
        "        if let Some(kv) = stored {",
        "            Some(kv) => {",
        "        let f = |kv| kv;",
        "        std::mem::swap(&mut kv, &mut other);",
        "        let kv = om::kv_inline(None);",
    ] {
        assert!(!ok(mark, &[LET, other, mark]), "{other}");
    }
    for binding in [
        "        let mut kv = om::kv_inline(None);",
        "        let kv: KvRead = om::kv_inline(None);",
        "        let kv = KvRead::Stored;",
        "        let kv = if deq { om::kv_inline(Some(dt)) } else { KvRead::Stored };",
        "        let kv = pick(om::kv_inline(None));",
    ] {
        assert!(!ok(mark, &[binding, mark]), "{binding}");
    }
    assert!(!ok(mark, &[mark]), "no binding at all");
}

/// Every shader that rounds a decoded KV cache to f16 is in [`KV_F16_INLINE`], and every
/// recorder method that builds one of those variants marks each of its dispatches with K and V
/// taken from [`kv_inline`] (or [`KvRead::F16Inline`]) as [`kv_from_inline`] reads it, never
/// as stored: an attention kernel that rounds its KV inside cannot be declared as reading it
/// as stored.
#[test]
fn every_f16_rounding_kv_read_is_declared() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut found = Vec::new();
    for e in std::fs::read_dir(&dir).expect("the shader directory") {
        let path = e.expect("a shader entry").path();
        if path.extension().is_some_and(|x| x == "comp") {
            let src = std::fs::read_to_string(&path).expect("a readable shader");
            if rounds_decoded_kv(&src) {
                found.push(path.file_stem().unwrap().to_string_lossy().into_owned());
            }
        }
    }
    found.sort();
    let mut listed: Vec<String> = KV_F16_INLINE.iter().map(|(s, _)| s.to_string()).collect();
    listed.sort();
    assert_eq!(
        found, listed,
        "the shaders that round a decoded KV cache to f16 (left) are not the ones \
         `KV_F16_INLINE` lists (right)"
    );
    let files = recorder_source_files();
    // Each method's name and lines; a file's lines before its first method head belong to none.
    let mut methods: Vec<(&str, Vec<&str>)> = Vec::new();
    for (_, body) in &files {
        let first = methods.len();
        for line in body.lines() {
            let code = line.split("//").next().unwrap_or("");
            if let Some(name) = method_head(code) {
                methods.push((name, Vec::new()));
            } else if methods.len() > first
                && let Some((_, lines)) = methods.last_mut()
            {
                lines.push(code);
            }
        }
    }
    let mut wrong = Vec::new();
    for (_, builders) in KV_F16_INLINE {
        for b in *builders {
            let call = format!("crate::kernels::{b}(");
            let users: Vec<_> = methods
                .iter()
                .filter(|(_, lines)| lines.iter().any(|l| l.contains(&call)))
                .collect();
            assert!(!users.is_empty(), "no recorder method builds `{b}`");
            for (name, lines) in users {
                let mut marks = 0;
                for m in lines {
                    // `kv_from_inline` reads no `self.math_in(..)` line, so one here is refused
                    // until it does.
                    if m.contains("self.math(") || m.contains("self.math_in(") {
                        marks += 1;
                        if !kv_from_inline(m, lines) {
                            wrong.push(format!("{name}: {}", m.trim()));
                        }
                    }
                }
                assert!(marks > 0, "`{name}` builds `{b}` and marks nothing");
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "methods building a kernel that rounds its KV to f16 declare it read as stored: \
         {wrong:#?}"
    );
}

/// Every dispatch the recorder records outside its dispatch helpers is marked in its source: a
/// `self.math(..)`, `self.math_in(..)`, `self.rounds(..)`, `self.rounds_tail(..)` or
/// `self.neutral()` since the dispatch before it in the same method. A dispatch in a `match` arm
/// (`=> self.dispatch…`) shares the mark before its `match` with the other arms, so it needs one
/// without taking it. A dispatch of a kernel [`NARROW`] names (in a method it lists, or after a
/// literal it lists) is marked as rounding, and a rounding mark names as many outputs as its
/// dispatch writes: checked where the source gives both as literals, and the methods where it
/// does not are listed here. Read off the source because the dispatches a model reaches depend
/// on the device: a GPU run cannot see them all.
#[test]
fn every_recorder_dispatch_is_marked() {
    #[derive(Clone, Copy, PartialEq)]
    enum Armed {
        No,
        Math,
        Rounds,
        Neutral,
    }
    const HELPERS: &[&str] = &[
        "dispatch",
        "dispatch_wide",
        "dispatch3",
        "dispatch_indirect",
        "dispatch_gemv_chunked",
        "stamp",
    ];
    let rounding_methods: Vec<&str> = NARROW
        .iter()
        .flat_map(|(_, n)| match n {
            Narrow::Methods(m) => m.to_vec(),
            _ => Vec::new(),
        })
        .collect();
    let literals: Vec<String> = NARROW
        .iter()
        .filter_map(|(_, n)| match n {
            Narrow::Kernel(k) => Some(format!("\"{k}\"")),
            _ => None,
        })
        .collect();
    // Without their comments, so a call's arguments can be read across lines.
    let files: Vec<(String, String)> = recorder_source_files()
        .into_iter()
        .map(|(file, body)| {
            let code = body
                .lines()
                .map(|l| format!("{}\n", l.split("//").next().unwrap_or("")))
                .collect();
            (file, code)
        })
        .collect();
    let mut checked = 0usize;
    let mut per_file: Vec<(&str, usize)> = Vec::new();
    let mut methods_seen = Vec::new();
    let mut literals_seen = 0usize;
    let mut unmarked = Vec::new();
    let mut not_rounding = Vec::new();
    let (mut counted, mut uncounted, mut miscounted) = (0usize, Vec::new(), Vec::new());
    for (file, body) in &files {
        let (mut method, mut armed, mut rounding_literal) = ("", Armed::No, false);
        let before = checked;
        let mut marked = None;
        let mut at_byte = 0;
        for (i, code) in body.split_inclusive('\n').enumerate() {
            let line_at = at_byte;
            at_byte += code.len();
            let code = code.trim_end_matches('\n');
            if let Some(name) = method_head(code) {
                method = name;
                methods_seen.push(method);
                armed = Armed::No;
                rounding_literal = false;
                continue;
            }
            if HELPERS.contains(&method) {
                continue;
            }
            if literals.iter().any(|l| code.contains(l.as_str())) {
                rounding_literal = true;
                literals_seen += 1;
            }
            if code.contains("self.math(") || code.contains("self.math_in(") {
                armed = Armed::Math;
                continue;
            }
            let rounding = code
                .find("self.rounds(")
                .or_else(|| code.find("self.rounds_tail("));
            if let Some(at) = rounding {
                armed = Armed::Rounds;
                marked = marked_outputs(&body[line_at + at..]);
                continue;
            }
            if code.contains("self.neutral()") {
                armed = Armed::Neutral;
                continue;
            }
            let dispatch = code.contains("self.stamp(")
                || code.match_indices("self.dispatch").any(|(at, m)| {
                    code[at + m.len()..]
                        .trim_start_matches(|c: char| c.is_alphanumeric() || c == '_')
                        .starts_with('(')
                });
            if !dispatch {
                continue;
            }
            checked += 1;
            let at = format!("{file}, line {} in {method}", i + 1);
            if armed == Armed::Rounds {
                let call = line_at + code.find("self.dispatch").expect("a rounding dispatch");
                let written = call_args(&body[call..])[2].parse::<usize>().ok();
                match (marked, written) {
                    (Some(m), Some(w)) if m == w => counted += 1,
                    (Some(m), Some(w)) => miscounted.push(format!("{at}: {m} marked, {w} written")),
                    _ => uncounted.push(method),
                }
            }
            if armed == Armed::No {
                unmarked.push(at.clone());
            }
            let rounds = rounding_methods.contains(&method) || rounding_literal;
            if rounds && armed != Armed::Rounds {
                not_rounding.push(at);
            }
            if !code.contains("=>") {
                armed = Armed::No;
                rounding_literal = false;
            }
        }
        per_file.push((file.as_str(), checked - before));
    }
    // The files on disk, listed here apart from `recorder_source_files`, so a file or a
    // subdirectory of `recorder/` that the scan does not read is named, not skipped.
    let mut on_disk = vec!["recorder.rs".to_string()];
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/recorder");
    for e in std::fs::read_dir(&dir).expect("the recorder submodule directory") {
        let path = e.expect("a submodule entry").path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        assert!(
            !path.is_dir() || name.ends_with("_tests"),
            "recorder/{name} is a directory: the scan reads only top-level files"
        );
        if name.ends_with(".rs") && !name.ends_with("_tests.rs") {
            on_disk.push(format!("recorder/{name}"));
        }
    }
    on_disk.sort();
    let mut scanned: Vec<String> = per_file.iter().map(|(f, _)| f.to_string()).collect();
    scanned.sort();
    assert_eq!(on_disk, scanned, "the scan skipped a recorder source file");
    assert!(
        miscounted.is_empty(),
        "rounding marks that do not name their dispatch's outputs: {miscounted:#?}"
    );
    assert!(counted > 0, "no rounding mark's count was compared");
    uncounted.dedup();
    assert_eq!(
        uncounted,
        ["quant_q8_with", "quant_q8_lo", "quant_q8_gather_with"],
        "the methods whose output counts the scan cannot read"
    );
    // Every file the scan reads must hold dispatches, or be named in `NO_DISPATCHES` with its
    // reason: a module that drops out of `recorder_source_files`, or whose dispatches move
    // somewhere the scan does not read, then fails by name instead of passing with fewer checks.
    const NO_DISPATCHES: &[(&str, &str)] = &[
        (
            "recorder/work_cut.rs",
            "the work-bound machinery (timestamps, cutting a grid into ranges, accounting): it \
             implements `record_dispatch` and `rollover` and makes no marked dispatch itself",
        ),
        (
            "recorder/choose.rs",
            "the kernel choosers (free functions from a tuning set, a dtype and a shape to a \
             build, tile or row count): they record nothing",
        ),
        (
            "recorder/choose_expert.rs",
            "the expert GEMM choosers (the tile, the stride and the kernel table): they record \
             nothing",
        ),
        (
            "recorder/choose_prefill.rs",
            "the prefill attention choosers (builds and shared-memory tiles): they record nothing",
        ),
        (
            "recorder/submit.rs",
            "closing and submitting a recording (finish, replay recording, the global and seed \
             barriers, timestamps): it records barriers and timestamps, and no marked dispatch",
        ),
        (
            "recorder/op_tap.rs",
            "the op tap's buffer copy and the barriers around it: no dispatch, and nothing the \
             precision log is to see",
        ),
        (
            "recorder.rs",
            "the core: the struct, its small accessors and the shared constants; every op that \
             marks a dispatch lives in a family module",
        ),
        (
            "recorder/bda_chunk.rs",
            "the BDA addressing caps and `dispatch_gemv_chunked`, one of the `HELPERS` the scan \
             skips: its callers mark the kernel",
        ),
        (
            "recorder/binding.rs",
            "descriptor pools and buffer bindings: no dispatch",
        ),
        (
            "recorder/checks.rs",
            "the dispatch sites' checks and grid counts (free functions): they record nothing",
        ),
        (
            "recorder/construct.rs",
            "opening a recorder and its query pools: no dispatch",
        ),
        (
            "recorder/dispatch.rs",
            "the dispatch helpers in `HELPERS`, which the scan skips",
        ),
        (
            "recorder/hazard.rs",
            "hazard tracking and barriers: no dispatch",
        ),
        ("recorder/marks.rs", "the marks themselves: no dispatch"),
        (
            "recorder/pending.rs",
            "waiting for and accounting a submitted segment: it records nothing",
        ),
        (
            "recorder/recorded.rs",
            "replaying a finished recording: it records nothing",
        ),
        (
            "recorder/stamps.rs",
            "the dispatch count, the labels and `stamp`, one of the `HELPERS` the scan skips: \
             no marked dispatch",
        ),
    ];
    let silent: Vec<_> = per_file
        .iter()
        .filter(|(f, n)| *n == 0 && !NO_DISPATCHES.iter().any(|(a, _)| a == f))
        .map(|(f, _)| *f)
        .collect();
    assert!(
        silent.is_empty(),
        "recorder files with no dispatch the scan could check: {silent:?}"
    );
    let stale: Vec<_> = NO_DISPATCHES
        .iter()
        .filter(|(a, _)| per_file.iter().any(|(f, n)| f == a && *n > 0))
        .collect();
    assert!(
        stale.is_empty(),
        "`NO_DISPATCHES` names a file that has dispatches: {stale:?}"
    );
    let missing: Vec<_> = rounding_methods
        .iter()
        .filter(|m| !methods_seen.contains(m))
        .collect();
    assert!(missing.is_empty(), "`NARROW` names no method: {missing:?}");
    assert!(
        literals_seen >= literals.len(),
        "a `NARROW` kernel name is not in the recorder"
    );
    assert!(unmarked.is_empty(), "unmarked dispatches: {unmarked:#?}");
    assert!(
        not_rounding.is_empty(),
        "dispatches of a narrow-storing kernel not marked as rounding: {not_rounding:#?}"
    );
}

/// `src`'s `const uint <name> = <n>u;` for one of `names`, the first it declares.
fn declared_width(src: &str, names: &[&str]) -> Option<(String, usize)> {
    src.lines().find_map(|l| {
        let rest = l.trim().strip_prefix("const uint ")?;
        let (name, value) = rest.split_once(" = ")?;
        let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
        let n = digits
            .parse()
            .ok()
            .filter(|_| value[digits.len()..].starts_with('u'))?;
        names.contains(&name).then(|| (name.to_string(), n))
    })
}

/// Every flash kernel (a shader that includes `attn_flash_softmax.glsl` and loops over blocks
/// of keys) holds [`FLASH_KV_TILE`] keys in a block, which is the `kv_tile` [`attn_flash`]
/// declares: the CPU's emulation rounds P against the running max of each block of that
/// many keys. The include itself fixes no width, so its includers are the ones that hold it.
#[test]
fn every_flash_kernel_blocks_keys_by_the_declared_tile() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut flash = Vec::new();
    for e in std::fs::read_dir(&dir).expect("the shader directory") {
        let path = e.expect("a shader entry").path();
        if path.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("a readable shader");
        if !src.contains("#include \"attn_flash_softmax.glsl\"") {
            continue;
        }
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        // The split-K combine merges partials: no block of keys.
        if name == "attn_flash_combine" {
            continue;
        }
        // One build per head dim, each with a block of its own, which its declaration names.
        if name == "attn_flash_cm8" {
            let widths: Vec<usize> = src
                .lines()
                .filter_map(|l| declared_width(l, &["BN"]))
                .map(|(_, width)| width)
                .collect();
            let declared = [128, 256].map(|hd| match attn_flash_cm8(hd) {
                Precision::Attention {
                    kv_tile: Some(tile),
                    kv_tile_aligned: true,
                    ..
                } => tile as usize,
                other => panic!("{other:?} declares no grid of keys"),
            });
            assert_eq!(widths, declared, "{name}'s BN at head dims 128 and 256");
            flash.push(name);
            continue;
        }
        let (var, width) = declared_width(&src, &["BN", "BC"])
            .unwrap_or_else(|| panic!("{name} declares no block of keys"));
        assert_eq!(width, FLASH_KV_TILE, "{name}'s {var}");
        flash.push(name);
    }
    flash.sort();
    assert_eq!(
        flash,
        [
            "attn_flash",
            "attn_flash_cm2",
            "attn_flash_cm8",
            "attn_flash_own",
            "attn_flash_partial",
            "attn_flash_reg",
            "attn_flash_sg",
            "attn_flash_warp"
        ]
    );
    assert!(
        std::fs::read_to_string(dir.join("attn_flash_softmax.glsl"))
            .expect("the shared softmax")
            .contains("FLASH_SOFTMAX_ROW")
    );
    assert_eq!(
        declared_width("const uint BN = 64u; // keys", &["BN"]),
        Some(("BN".into(), 64))
    );
    assert_eq!(declared_width("const uint BN = 64;", &["BN"]), None);
}

/// The descriptors say what their kernels do: the flash declaration carries the block width
/// and no scaled Q, the three-pass one scales Q and holds a whole row, and the scalar and
/// latent-attention ones do neither. Only `attn_qk` and `attn_qk_warp` scale Q into f16.
#[test]
fn the_attention_declarations_carry_their_kernels_q_scaling_and_block_width() {
    let fields = |p| match p {
        Precision::Attention {
            q_scaled, kv_tile, ..
        } => (q_scaled, kv_tile),
        Precision::Linear { .. } => unreachable!("an attention declaration"),
    };
    let tile = Some(FLASH_KV_TILE as u32);
    assert_eq!(fields(ATTN_FLASH), (false, tile));
    assert_eq!(
        fields(attn_flash(KvRead::F16Inline, KvRead::Stored)),
        (false, tile)
    );
    assert_eq!(fields(ATTN_THREE_PASS), (true, None));
    assert_eq!(fields(ATTN_THREE_PASS_S16), (true, None));
    for scalar in [
        ATTN_F32,
        ATTN_F32_Q,
        attn_f32(KvRead::F16Inline, KvRead::F16Inline),
    ] {
        assert_eq!(fields(scalar), (false, None));
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut scaling = Vec::new();
    for e in std::fs::read_dir(&dir).expect("the shader directory") {
        let path = e.expect("a shader entry").path();
        if path.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        let src = std::fs::read_to_string(&path).expect("a readable shader");
        if src.contains("float16_t(float(q[") && src.contains("* pc.scale)") {
            scaling.push(path.file_stem().unwrap().to_string_lossy().into_owned());
        }
    }
    scaling.sort();
    assert_eq!(scaling, ["attn_qk", "attn_qk_warp"]);
}

/// The phase is set from a `Drop` (the runner's canvas step), which a panic inside the log
/// unwinds through.
#[test]
fn the_phase_can_be_set_after_a_panic_inside_the_log() {
    let log = PrecisionLog::default();
    log.enable();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _held = log.state.lock().expect("not yet poisoned");
        panic!("a broken invariant of the log");
    }))
    .expect_err("panicked");
    log.set_phase(Phase::Decode);
    assert!(log.state.is_poisoned());
}
