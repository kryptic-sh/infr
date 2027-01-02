use super::*;
use infr_core::DType;
use infr_core::emulate::order::{Int8Order, Lanes, Term};
use infr_core::emulate::{self, LO_DIV};
use infr_core::graph::Graph;
use infr_core::precision::{Acc, DispatchTag, Inconsistent, KvRead, Untagged};
use infr_core::precision::{
    Act, Int8Block, Int8Quant, Int8Variant, OpRole, Precision, PrecisionReport, QRound, Rounds,
    ScaleType, Weight, graph_id,
};

const PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

fn linear(act: Act, weight: Weight) -> Precision {
    Precision::Linear {
        act,
        weight,
        acc: Acc::F32,
    }
}

fn tag(
    phase: Phase,
    role: OpRole,
    op: &'static str,
    index: u32,
    part: Part,
    prec: Option<Precision>,
    rounds: Option<Rounds>,
) -> DispatchTag {
    DispatchTag {
        phase,
        role,
        op,
        graph: 7,
        index,
        part,
        prec,
        rounds,
        kv: None,
        kernel: "k",
        router_row: false,
        order: None,
    }
}

fn report(tags: &[DispatchTag]) -> PrecisionReport {
    PrecisionReport::from_tags(tags, &[], &[])
}

#[test]
fn a_report_becomes_a_table_by_phase_graph_index_and_part() {
    let int8 = linear(
        Act::Int8 {
            quant: PLAIN,
            fused: false,
        },
        Weight::Int8Codes { min: MinSum::None },
    );
    let f16 = linear(Act::F16, Weight::F16 { exact: false });
    let r = report(&[
        tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            3,
            Part::Whole,
            Some(f16),
            None,
        ),
        tag(
            Phase::Decode,
            OpRole::Linear,
            "Linear",
            3,
            Part::Whole,
            Some(int8),
            None,
        ),
        tag(
            Phase::Decode,
            OpRole::Linear,
            "MoeFfn",
            5,
            Part::ExpertsDown,
            Some(int8),
            None,
        ),
        tag(
            Phase::Decode,
            OpRole::KvWrite,
            "WriteKv",
            4,
            Part::Whole,
            None,
            Some(Rounds::Kv {
                src: Round::F16,
                dst: DType::Q4_0,
            }),
        ),
        tag(
            Phase::Decode,
            OpRole::Attention,
            "Attention",
            6,
            Part::Whole,
            Some(Precision::Attention {
                q: Round::F16,
                k: KvRead::Stored,
                v: KvRead::Stored,
                s: Round::None,
                p: Round::None,
                acc: Acc::F32,
                q_scaled: false,
                kv_tile: None,
                kv_tile_aligned: false,
            }),
            None,
        ),
    ]);
    let e = Emulation::from_report(&r).unwrap();
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 3, Part::Whole),
        Some(LinearEmu {
            act: ActEmu::Round(Round::F16),
            weight: Round::F16,
            min: MinSum::None,
        })
    );
    assert_eq!(
        e.linear(Phase::Decode, 7, 0, 3, Part::Whole).unwrap().act,
        ActEmu::Int8(PLAIN)
    );
    assert_eq!(
        e.linear(Phase::Decode, 7, 0, 5, Part::ExpertsDown)
            .unwrap()
            .act,
        ActEmu::Int8(PLAIN)
    );
    assert_eq!(e.linear(Phase::Decode, 7, 0, 5, Part::Router), None);
    assert_eq!(e.linear(Phase::Decode, 8, 0, 3, Part::Whole), None);
    assert_eq!(e.kv_source(Phase::Decode, 7, 0, 4), Round::F16);
    assert_eq!(e.kv_source(Phase::Prefill, 7, 0, 4), Round::None);
    assert_eq!(
        e.attention(Phase::Decode, 7, 0, 6),
        Some(AttnEmu {
            q: Round::F16,
            ..AttnEmu::F32
        })
    );
    assert_eq!(e.attention(Phase::Prefill, 7, 0, 6), None);
}

#[test]
fn a_run_the_table_cannot_reproduce_is_refused() {
    let f32l = linear(Act::F32, Weight::Widened);
    let f16 = linear(Act::F16, Weight::Widened);
    // Two precisions for one op in one run.
    let r = report(&[
        tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            1,
            Part::Whole,
            Some(f32l),
            None,
        ),
        tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            1,
            Part::Whole,
            Some(f16),
            None,
        ),
    ]);
    assert!(matches!(
        Emulation::from_report(&r),
        Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 1, Part::Whole)]
    ));
    // An inconsistent dispatch.
    let bad = Inconsistent {
        phase: Phase::Decode,
        op: "Linear",
        graph: 7,
        index: 1,
        kernel: "k",
        declared: f32l,
        read: None,
        weight: None,
    };
    let r = PrecisionReport::from_tags(&[], &[], &[bad]);
    assert_eq!(
        Emulation::from_report(&r).unwrap_err(),
        Refusal::Inconsistent(1)
    );
    // An untagged kernel.
    let u = Untagged {
        phase: Phase::Decode,
        role: OpRole::Linear,
        op: "Linear",
        kernel: Some("k"),
    };
    let r = PrecisionReport::from_tags(&[], &[u], &[]);
    assert!(matches!(
        Emulation::from_report(&r),
        Err(Refusal::Untagged(_))
    ));
    // Precisions this emulation does not reproduce.
    for (op, part, p) in [
        ("Linear", Part::Whole, linear(Act::Fp8, Weight::Fp8)),
        ("Linear", Part::Whole, linear(Act::F32, Weight::Fp8)),
        (
            "Linear",
            Part::Whole,
            linear(
                Act::Int8 {
                    quant: Int8Quant {
                        block: Int8Block::Row,
                        variant: Int8Variant::Outlier,
                        ..PLAIN
                    },
                    fused: false,
                },
                Weight::Widened,
            ),
        ),
        (
            "MoeFfn",
            Part::ExpertsGateUp,
            linear(Act::F32, Weight::F16 { exact: false }),
        ),
    ] {
        let r = report(&[tag(
            Phase::Decode,
            OpRole::Linear,
            op,
            2,
            part,
            Some(p),
            None,
        )]);
        assert!(
            matches!(
                Emulation::from_report(&r),
                Err(Refusal::Unsupported { index: 2, .. })
            ),
            "{op} {p:?}"
        );
    }
}

#[test]
fn an_int8_activation_decodes_as_its_consumers_read_it() {
    let mut x = vec![0f32; 32];
    x[..4].copy_from_slice(&[127.0, 2.5, -3.0, 1000.0 / 8.0]);
    let e = emulate::quantize(PLAIN, &x).unwrap();
    let back = decode_int8(PLAIN, &x).unwrap();
    for i in 0..32 {
        assert_eq!(back[i], f32::from(e.codes[i]) * e.dact[0]);
    }
    // A split outlier block carries its outlier whole: code times scale plus the remainder.
    let outlier = Int8Quant {
        variant: Int8Variant::Outlier,
        ..PLAIN
    };
    let mut x = vec![0.5f32; 32];
    x[3] = 1000.0;
    let back = decode_int8(outlier, &x).unwrap();
    let e = emulate::quantize(outlier, &x).unwrap();
    let (rem, lane) = e.hres[0].unwrap();
    assert_eq!(lane, 3);
    assert_eq!(back[3], f32::from(e.codes[3]) * e.dact[0].abs() + rem);
    assert!((back[3] - 1000.0).abs() <= 1000.0 * f32::EPSILON);
    // Two codes: within half a second step of the element.
    let two = Int8Quant {
        variant: Int8Variant::TwoCode,
        ..PLAIN
    };
    let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
    let back = decode_int8(two, &x).unwrap();
    let d = emulate::quantize(two, &x).unwrap().dact[0];
    for (b, v) in back.iter().zip(&x) {
        assert!(
            (b - v).abs() <= d / (2.0 * LO_DIV) * 1.001,
            "{b} against {v}"
        );
    }
}

#[test]
fn a_uniform_table_answers_every_op_by_part() {
    let f16 = LinearEmu {
        act: ActEmu::Round(Round::F16),
        weight: Round::None,
        min: MinSum::None,
    };
    let e = Emulation::uniform_by_part(
        |p| {
            if p == Part::ExpertsDown {
                f16
            } else {
                LinearEmu::F32
            }
        },
        Round::Bf16,
    );
    for phase in [Phase::Prefill, Phase::Decode] {
        for part in PARTS {
            let want = if part == Part::ExpertsDown {
                f16
            } else {
                LinearEmu::F32
            };
            assert_eq!(
                e.linear(phase, 3, 0, 9, part),
                Some(want),
                "{phase:?} {part:?}"
            );
        }
        assert_eq!(e.kv_source(phase, 3, 0, 9), Round::Bf16);
        assert_eq!(e.attention(phase, 3, 0, 9), Some(AttnEmu::F32));
    }
}

/// The weight formats of [`run_moe`]'s router and expert banks: the gate bank (gate and up
/// fused when `up` is `None`), a split up bank, and the down bank.
#[derive(Clone, Copy)]
struct Banks {
    router: DType,
    gate: DType,
    up: Option<DType>,
    down: DType,
}

/// f32 banks, gate and up fused.
const F32_FUSED: Banks = Banks {
    router: DType::F32,
    gate: DType::F32,
    up: None,
    down: DType::F32,
};

/// An f32 gate bank beside a Q8_0 up bank.
const Q8_UP: Banks = Banks {
    router: DType::F32,
    gate: DType::F32,
    up: Some(DType::Q8_0),
    down: DType::F32,
};

/// One `Op::MoeFfn` run on an emulated reference of `emulation` (`None`: built from a report
/// filing, for that op, each part in `parts` at f32), returning its output, its weights in
/// the formats `banks` says.
fn run_moe(
    emulation: Option<Emulation>,
    parts: &[Part],
    banks: Banks,
) -> infr_core::error::Result<Vec<f32>> {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::{Activation, MoeGating, Op};
    use infr_core::tensor::TensorDesc;
    // 256 wide: a whole K-quant block per row.
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let split = banks.up.is_some();
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], banks.router));
    let gate_rows = if split { nff } else { 2 * nff };
    let gui = g.weight(TensorDesc::new(vec![n_expert, gate_rows, ne], banks.gate));
    let up_dt = banks.up.unwrap_or(DType::F32);
    let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], up_dt));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], banks.down));
    let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gui,
        up_exps: if split { ui } else { gui },
        down_exps: di,
        in_scale: None,
        down_scale: None,
        fused_gate_up: !split,
        ungated: false,
        router_ne: 0,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 1,
        n_expert_groups_used: 1,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let emulation = emulation.unwrap_or_else(|| {
        let f32l = Precision::Linear {
            act: Act::F32,
            weight: Weight::Widened,
            acc: infr_core::precision::Acc::F32,
        };
        let tags: Vec<DispatchTag> = parts
            .iter()
            .map(|&part| DispatchTag {
                graph: graph_id(&g),
                index: 0,
                ..tag(
                    Phase::Prefill,
                    OpRole::Linear,
                    "MoeFfn",
                    0,
                    part,
                    Some(f32l),
                    None,
                )
            })
            .collect();
        Emulation::from_report(&report(&tags)).unwrap()
    });
    let be = crate::CpuBackend::reference_emulating(
        std::sync::Arc::new(infr_core::config::Config::default()),
        std::sync::Arc::new(emulation),
        false,
        false,
    );
    // `v` stored as `dt`.
    let upload = |dt: DType, v: Vec<f32>, usage| {
        let bytes = match dt {
            DType::F32 => bytemuck::cast_slice(&v).to_vec(),
            DType::Q8_0 => {
                let mut q = vec![0u8; infr_gguf::nbytes(dt, v.len())];
                crate::kvquant::quantize_q8_0_row(&v, &mut q);
                q
            }
            DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 => {
                let mut q = vec![0u8; infr_gguf::nbytes(dt, v.len())];
                crate::kvquant::quantize_row(dt, &v, &mut q);
                q
            }
            // The K-quants have no host quantizer here: a valid weight of the same size.
            _ => infr_testkit::synth_weight(dt, v.len(), 0x5eed),
        };
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), &bytes).unwrap();
        b
    };
    let sin = |n: usize, step: f32| (0..n).map(|i| (i as f32 * step).sin()).collect();
    let xb = upload(DType::F32, sin(ne, 0.11), BufferUsage::Activations);
    let rb = upload(banks.router, sin(n_expert * ne, 0.37), BufferUsage::Weights);
    let gub = upload(
        banks.gate,
        sin(n_expert * gate_rows * ne, 0.017),
        BufferUsage::Weights,
    );
    let db = upload(
        banks.down,
        sin(n_expert * ne * nff, 0.029),
        BufferUsage::Weights,
    );
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| (i as f32 * 0.023).cos())
        .collect();
    let ub = upload(up_dt, up, BufferUsage::Weights);
    let yb = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gui, gub.as_ref());
    bind.bind(ui, ub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(yi, yb.as_ref());
    let plan = be.compile(&g).unwrap();
    be.execute(plan.as_ref(), &bind)?;
    let mut out = vec![0u8; ne * 4];
    be.download(yb.as_ref(), &mut out).unwrap();
    Ok(out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

/// A report of two forwards of one graph in which op 3 ran an int8 kernel and then an f32
/// one, and op 4 ran alike in both.
fn two_forwards(first: Precision, second: Precision) -> PrecisionReport {
    two_forwards_of(first, second, None)
}

/// [`two_forwards`] with the GPU run's count of the graph's forwards, `counted`.
fn two_forwards_of(
    first: Precision,
    second: Precision,
    counted: Option<GraphForwards>,
) -> PrecisionReport {
    let op3 = |p| {
        tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            3,
            Part::Whole,
            Some(p),
            None,
        )
    };
    let f32l = linear(Act::F32, Weight::Widened);
    let op4 = tag(
        Phase::Prefill,
        OpRole::Linear,
        "Linear",
        4,
        Part::Whole,
        Some(f32l),
        None,
    );
    let (a, b) = (op3(first), op3(second));
    PrecisionReport::from_forward_tags(
        [(0, &a), (0, &op4), (1, &b), (1, &op4)],
        counted.map(|f| (Phase::Prefill, 7, f)),
        &[],
        &[],
    )
}

fn int8_linear() -> Precision {
    linear(
        Act::Int8 {
            quant: PLAIN,
            fused: false,
        },
        Weight::Int8Codes { min: MinSum::None },
    )
}

/// The short last chunk of a prefill runs other kernels than the chunks before it, in the
/// same graph: each forward's op is emulated with its own precision, and an op every forward
/// ran alike answers every forward. A forward that filed nothing has no entry, unless the GPU
/// run says it replayed a recording: then it takes the last forward before it that filed.
#[test]
fn an_op_whose_forwards_ran_two_precisions_is_emulated_forward_by_forward() {
    let f32l = linear(Act::F32, Weight::Widened);
    let e = Emulation::from_report(&two_forwards(int8_linear(), f32l))
        .unwrap_or_else(|r| panic!("{r}"));
    let act = |e: &Emulation, forward, index| {
        e.linear(Phase::Prefill, 7, forward, index, Part::Whole)
            .map(|l| l.act)
    };
    assert_eq!(act(&e, 0, 3), Some(ActEmu::Int8(PLAIN)));
    assert_eq!(act(&e, 1, 3), Some(ActEmu::None));
    assert_eq!(act(&e, 2, 3), None, "a forward that filed nothing");
    for forward in 0..3 {
        assert_eq!(act(&e, forward, 4), Some(ActEmu::None));
    }
    let replayed = Emulation::from_report(&two_forwards_of(
        int8_linear(),
        f32l,
        Some(GraphForwards {
            run: 4,
            replayed: vec![2],
        }),
    ))
    .unwrap_or_else(|r| panic!("{r}"));
    assert_eq!(
        act(&replayed, 2, 3),
        Some(ActEmu::None),
        "replays forward 1"
    );
    assert_eq!(act(&replayed, 3, 3), None, "neither filed nor replayed");
    // An op first filed in forward 1 has no entry for forward 0.
    let later = tag(
        Phase::Prefill,
        OpRole::Linear,
        "Linear",
        5,
        Part::Whole,
        Some(f32l),
        None,
    );
    let i8_later = DispatchTag {
        prec: Some(int8_linear()),
        ..later
    };
    let r = PrecisionReport::from_forward_tags([(1, &later), (2, &i8_later)], [], &[], &[]);
    let e = Emulation::from_report(&r).unwrap_or_else(|r| panic!("{r}"));
    assert_eq!(e.linear(Phase::Prefill, 7, 0, 5, Part::Whole), None);
    assert_eq!(
        e.linear(Phase::Prefill, 7, 2, 5, Part::Whole)
            .map(|l| l.act),
        Some(ActEmu::Int8(PLAIN))
    );
    // The same rule, as `filed_forward` hands it out.
    let filed = |e: &Emulation, forward, index| e.filed_forward(Phase::Prefill, 7, index, forward);
    let shared = Emulation::from_report(&two_forwards(int8_linear(), f32l)).unwrap();
    assert_eq!(filed(&shared, 1, 4), Some(None), "every forward shares it");
    assert_eq!(filed(&replayed, 1, 3), Some(Some(1)), "its own forward");
    assert_eq!(filed(&replayed, 2, 3), Some(Some(1)), "a replayed forward");
    assert_eq!(filed(&replayed, 3, 3), None, "refused");
}

/// A table holds the emulated run's forwards to the GPU run's count of each graph: a forward
/// past it is an error as it runs, and a run that ends short of it is an error at the end. A
/// table made without counts checks nothing.
#[test]
fn the_emulated_run_must_execute_the_forwards_the_gpu_run_counted() {
    let f32l = linear(Act::F32, Weight::Widened);
    let counted = Emulation::from_report(&two_forwards_of(
        int8_linear(),
        f32l,
        Some(GraphForwards {
            run: 2,
            replayed: vec![],
        }),
    ))
    .unwrap_or_else(|r| panic!("{r}"));
    assert_eq!(counted.check_forward(Phase::Prefill, 7, 1), Ok(()));
    assert!(counted.check_forward(Phase::Prefill, 7, 2).is_err());
    assert_eq!(counted.check_forward(Phase::Decode, 7, 9), Ok(()));
    assert_eq!(counted.check_forward(Phase::Prefill, 8, 9), Ok(()));
    let ran = |n| HashMap::from([((Phase::Prefill, 7), n)]);
    assert_eq!(counted.check_forwards_run(&ran(2)), Ok(()));
    let short = counted.check_forwards_run(&ran(1)).unwrap_err();
    assert!(short.contains("GPU 2, emulated 1"), "{short}");
    assert!(counted.check_forwards_run(&HashMap::new()).is_err());
    let uncounted = Emulation::from_report(&two_forwards(int8_linear(), f32l)).unwrap();
    assert_eq!(uncounted.check_forward(Phase::Prefill, 7, 9), Ok(()));
    assert_eq!(uncounted.check_forwards_run(&HashMap::new()), Ok(()));
}

/// Two precisions for one op within one forward stay a conflict however the run's forwards
/// are numbered.
#[test]
fn two_precisions_in_one_forward_are_still_refused() {
    let f32l = linear(Act::F32, Weight::Widened);
    let op3 = |p| {
        tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            3,
            Part::Whole,
            Some(p),
            None,
        )
    };
    let (a, b) = (op3(int8_linear()), op3(f32l));
    let r = PrecisionReport::from_forward_tags([(0, &a), (1, &a), (1, &b)], [], &[], &[]);
    assert!(
        matches!(
            Emulation::from_report(&r),
            Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 3, Part::Whole)]
        ),
        "{r}"
    );
}

/// A table that rounds an op one way in one forward and another way in the next keys the
/// cache apart from a table that rounds it either way in every forward, and from the same
/// two forwards swapped.
#[test]
fn a_table_filed_by_forward_has_its_own_fingerprint() {
    let f32l = linear(Act::F32, Weight::Widened);
    let fp = |r: &PrecisionReport| {
        Emulation::from_report(r)
            .unwrap_or_else(|r| panic!("{r}"))
            .fingerprint()
    };
    let by_forward = fp(&two_forwards(int8_linear(), f32l));
    let swapped = fp(&two_forwards(f32l, int8_linear()));
    let all_f32 = fp(&two_forwards(f32l, f32l));
    let all_int8 = fp(&two_forwards(int8_linear(), int8_linear()));
    assert!(by_forward.contains("forward 1"), "{by_forward}");
    assert!(!all_f32.contains("forward"), "{all_f32}");
    let counted = |run| {
        fp(&two_forwards_of(
            int8_linear(),
            f32l,
            Some(GraphForwards {
                run,
                replayed: vec![2],
            }),
        ))
    };
    assert_ne!(counted(3), by_forward, "the counts are part of the key");
    assert_ne!(counted(3), counted(4));
    let all = [&by_forward, &swapped, &all_f32, &all_int8];
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(by_forward, fp(&two_forwards(int8_linear(), f32l)));
}

/// An int8 Linear's tag of op `index`, its kernel `kernel` declared to sum over `lanes` lanes.
fn ordered(index: u32, kernel: &'static str, lanes: Option<usize>) -> DispatchTag {
    let mut t = tag(
        Phase::Decode,
        OpRole::Linear,
        "Linear",
        index,
        Part::Whole,
        Some(int8_linear()),
        None,
    );
    t.kernel = kernel;
    t.order = lanes.map(|n| ReduceOrder::Int8Lanes {
        order: Int8Order {
            lanes: Lanes::Strided(n),
            term: Term::ScaledThenMinusMin,
        },
        form: Term::ScaledThenMinusMin.form(),
    });
    t
}

fn fingerprint_of(tags: &[DispatchTag]) -> String {
    Emulation::from_report(&report(tags))
        .unwrap_or_else(|r| panic!("{r}"))
        .fingerprint()
}

/// The order is part of a table's identity where one was filed, and a report that filed none
/// keys as if there were no orders.
#[test]
fn an_ops_declared_order_keys_the_cache_and_none_adds_nothing() {
    let other = ordered(1, "b", Some(64));
    let of = |lanes| fingerprint_of(&[ordered(0, "a", lanes), other]);
    let (none, two, four) = (of(None), of(Some(64)), of(Some(16)));
    assert_ne!(two, four, "two orders of one op must key apart");
    assert_ne!(none, two);
    // Without its order lines, a table with orders is the table without them.
    let strip = |f: &str| {
        f.lines()
            .filter(|l| !l.starts_with("order "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let bare = fingerprint_of(&[
        ordered(0, "a", None),
        DispatchTag {
            order: None,
            ..other
        },
    ]);
    assert_eq!(strip(&two), bare);
    assert_eq!(strip(&four), bare);
    assert_eq!(
        strip(&none).lines().count() + 1,
        none.lines().count(),
        "only the other op filed an order: {none}"
    );
}

/// Kernels of one part that sum in different orders are not two precisions: the table still
/// builds, and keeps both orders in one order whichever was filed first.
#[test]
fn two_orders_of_one_precision_in_one_op_are_no_conflict() {
    let tags = [ordered(0, "a", Some(64)), ordered(0, "b", Some(16))];
    let r = report(&tags);
    assert!(r.decode.conflicts.is_empty(), "{r}");
    let entry = &r.decode.ops[&(7, 0)];
    assert_eq!(entry.orders.len(), 2, "{entry:?}");
    assert!(r.decode.forwards.is_empty(), "{r}");
    let print = fingerprint_of(&tags);
    assert_eq!(print, fingerprint_of(&[tags[1], tags[0]]));
    let lines: Vec<&str> = print.lines().filter(|l| l.starts_with("order ")).collect();
    assert_eq!(lines.len(), 1, "{print}");
    let at = |n: &str| lines[0].find(n).expect(n);
    assert!(at("Strided(16)") < at("Strided(64)"), "{print}");
}

/// What [`run_linear`] returns: each forward's output or the first execute's error, and the
/// backend's check of the forwards it ran.
type LinearRun = (Result<Vec<Vec<f32>>, String>, Result<(), String>);

/// One `Op::Linear` (op 0) executed `times` times on an emulated reference of `emulation`:
/// each forward's output, or the first execute's error, and the backend's check of the
/// forwards it ran ([`crate::CpuBackend::emulated_forwards_check`]).
fn run_linear(emulation: impl FnOnce(u64) -> Emulation, times: usize) -> LinearRun {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::Op;
    use infr_core::tensor::TensorDesc;
    let (in_f, out_f) = (64usize, 8usize);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let be = crate::CpuBackend::reference_emulating(
        std::sync::Arc::new(infr_core::config::Config::default()),
        std::sync::Arc::new(emulation(graph_id(&g))),
        false,
        false,
    );
    let upload = |v: Vec<f32>, usage| {
        let b = be.alloc(v.len() * 4, usage).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(&v)).unwrap();
        b
    };
    // Values no f16 holds, so rounding the activations to f16 moves the output.
    let xb = upload(
        (0..in_f).map(|i| (i as f32 * 0.37).sin() / 3.0).collect(),
        BufferUsage::Activations,
    );
    let wb = upload(
        (0..out_f * in_f).map(|i| (i as f32 * 0.11).cos()).collect(),
        BufferUsage::Weights,
    );
    let yb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(yi, yb.as_ref());
    let plan = be.compile(&g).unwrap();
    be.op_phase(Phase::Prefill);
    let run = || -> Result<Vec<f32>, String> {
        be.execute(plan.as_ref(), &bind)
            .map_err(|e| e.to_string())?;
        let mut out = vec![0u8; out_f * 4];
        be.download(yb.as_ref(), &mut out).unwrap();
        Ok(bytemuck::cast_slice::<u8, f32>(&out).to_vec())
    };
    let outs = (0..times).map(|_| run()).collect();
    (outs, be.emulated_forwards_check())
}

/// [`run_linear`] twice, each execute and the check expected to pass.
fn run_linear_twice(emulation: impl FnOnce(u64) -> Emulation) -> Vec<Vec<f32>> {
    let (outs, check) = run_linear(emulation, 2);
    check.unwrap_or_else(|e| panic!("{e}"));
    outs.unwrap_or_else(|e| panic!("{e}"))
}

/// The emulated reference counts the forwards of each graph it executes, as the GPU's
/// precision log does, and rounds each as the table filed that forward.
#[test]
fn each_forward_of_a_graph_runs_with_the_precision_its_gpu_forward_declared() {
    let f16 = linear(Act::F16, Weight::Widened);
    let f32l = linear(Act::F32, Weight::Widened);
    let table = |first, second| {
        move |graph: u64| {
            let t = |p| DispatchTag {
                graph,
                index: 0,
                ..tag(
                    Phase::Prefill,
                    OpRole::Linear,
                    "Linear",
                    0,
                    Part::Whole,
                    Some(p),
                    None,
                )
            };
            let (a, b) = (t(first), t(second));
            let counted = GraphForwards {
                run: 2,
                replayed: vec![],
            };
            Emulation::from_report(&PrecisionReport::from_forward_tags(
                [(0, &a), (1, &b)],
                [(Phase::Prefill, graph, counted)],
                &[],
                &[],
            ))
            .unwrap_or_else(|r| panic!("{r}"))
        }
    };
    let f16_out = run_linear_twice(table(f16, f16)).remove(0);
    let f32_out = run_linear_twice(table(f32l, f32l)).remove(0);
    assert_ne!(f16_out, f32_out, "rounding to f16 moved nothing");
    assert_eq!(
        run_linear_twice(table(f16, f32l)),
        [f16_out.clone(), f32_out.clone()]
    );
    assert_eq!(run_linear_twice(table(f32l, f16)), [f32_out, f16_out]);
    // A third forward the GPU run never ran fails as it runs; a run that stops after one
    // forward fails the check at its end.
    let (outs, _) = run_linear(table(f16, f32l), 3);
    let past = outs.unwrap_err();
    assert!(past.contains("which the GPU run ran 2 times"), "{past}");
    let (outs, check) = run_linear(table(f16, f32l), 1);
    assert!(outs.is_ok());
    assert!(check.unwrap_err().contains("GPU 2, emulated 1"));
}

/// A split gate/up's up GEMM takes the activation its own weight format is fed: a candidate
/// quantizer reaches a Q8_0 up bank behind an f32 gate bank, which it leaves alone.
#[test]
fn a_split_up_gemm_is_emulated_for_its_own_format() {
    let sim = ActSim {
        block: 32,
        keep: 0,
        ratio: 0,
        qmax: 7,
        split: false,
        sub: 0,
        emax: 0,
    };
    let candidate = Emulation::uniform(
        LinearEmu {
            act: ActEmu::Candidate {
                q8: sim,
                q8_32: sim,
            },
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    );
    let f32s = || Some(Emulation::uniform(LinearEmu::F32, Round::None));
    let plain = run_moe(f32s(), &[], Q8_UP).unwrap();
    let emulated = run_moe(Some(candidate), &[], Q8_UP).unwrap();
    assert_ne!(
        plain, emulated,
        "the Q8_0 up bank's activations were not simulated"
    );
    // Fused over f32 banks, the candidate leaves every GEMM alone.
    let fused = run_moe(f32s(), &[], F32_FUSED).unwrap();
    let candidate_fused = Emulation::uniform(
        LinearEmu {
            act: ActEmu::Candidate {
                q8: sim,
                q8_32: sim,
            },
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    );
    assert_eq!(
        run_moe(Some(candidate_fused), &[], F32_FUSED).unwrap(),
        fused
    );
}

#[test]
fn a_part_of_an_op_the_report_did_not_file_is_refused() {
    let all = [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown];
    run_moe(None, &all, F32_FUSED).expect("every part filed");
    for missing in all {
        let parts: Vec<Part> = all.into_iter().filter(|&p| p != missing).collect();
        let err = run_moe(None, &parts, F32_FUSED)
            .expect_err("a part missing")
            .to_string();
        assert!(err.contains(&format!("filed no {missing:?}")), "{err}");
    }
}

/// The sum order is part of a table's identity, but the default order adds nothing to its
/// fingerprint: the table's key is its own, with no order in it.
#[test]
fn the_reversed_sum_order_has_its_own_fingerprint_and_forward_adds_none() {
    let plain = Emulation::uniform(LinearEmu::F32, Round::None);
    assert_eq!(
        plain.fingerprint(),
        "uniform ExpertsDown LinearEmu { act: None, weight: None, min: None }\n\
             uniform ExpertsGateUp LinearEmu { act: None, weight: None, min: None }\n\
             uniform Router LinearEmu { act: None, weight: None, min: None }\n\
             uniform Whole LinearEmu { act: None, weight: None, min: None }\n\
             uniform kv None",
        "the pre-order fingerprint of an all-f32 uniform table"
    );
    assert_eq!(
        plain
            .clone()
            .with_sum_order(SumOrder::Forward)
            .fingerprint(),
        plain.fingerprint()
    );
    assert_eq!(Emulation::default().fingerprint(), "");
    let reversed = plain.clone().with_sum_order(SumOrder::Reversed);
    assert_ne!(reversed.fingerprint(), plain.fingerprint());
    assert_eq!(reversed.sum_order(), SumOrder::Reversed);
    assert_eq!(plain.sum_order(), SumOrder::Forward);
}

/// An attention entry says that its blocks lie on a grid only where they do. Without one its text is
/// what a stored offset report holds (`infr-llama`'s `tolerance/offsets.toml`), so a kernel that
/// brought the field did not make every stored report stale.
#[test]
fn an_attention_fingerprint_names_the_key_grid_only_where_there_is_one() {
    let of = |attention: AttnEmu| {
        let table = Emulation::uniform(LinearEmu::F32, Round::None).with_attention(attention);
        let print = table.fingerprint();
        let line = print.lines().find(|l| l.starts_with("uniform attention "));
        line.expect("an attention line").to_owned()
    };
    let tiled = AttnEmu {
        kv_tile: Some(64),
        ..AttnEmu::F32
    };
    assert_eq!(
        of(tiled),
        "uniform attention AttnEmu { q: None, k: None, v: None, s: None, p: None, \
         q_scaled: false, kv_tile: Some(64) }"
    );
    let aligned = AttnEmu {
        kv_tile_aligned: true,
        ..tiled
    };
    assert_eq!(
        of(aligned),
        "uniform attention AttnEmu { q: None, k: None, v: None, s: None, p: None, \
         q_scaled: false, kv_tile: Some(64), kv_tile_aligned: true }"
    );
}

/// Every explicit order sums the same products: each is close to the f64 sum, and the orders
/// differ from each other (a test that all were one order would pass the first check alone).
#[test]
fn the_explicit_sum_orders_all_sum_the_products_and_differ_from_each_other() {
    // 5000 terms of mixed magnitude (a fixed LCG, four decades) and sign, not a multiple of
    // 32, so every order meets a partial sub-block.
    let mut lcg = rngr::Lcg32::new(0x9E37_79B9);
    let mut next = || (lcg.next_u32() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
    let a: Vec<f32> = (0..5000).map(|i| next() * 10f32.powi(i % 4 - 1)).collect();
    let b: Vec<f32> = (0..5000).map(|_| next()).collect();
    let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let orders = [
        SumOrder::Pairwise,
        SumOrder::LaneTree64,
        SumOrder::Blocked32,
        SumOrder::Strided8,
    ];
    let sums: Vec<f32> = orders
        .iter()
        .map(|o| o.explicit_dot(&a, &b).expect("an explicit order"))
        .collect();
    for (o, &v) in orders.iter().zip(&sums) {
        assert!(
            ((v as f64 - exact) / exact).abs() < 1e-5,
            "{o:?}: {v} vs {exact}"
        );
    }
    for i in 0..sums.len() {
        for j in i + 1..sums.len() {
            assert_ne!(
                sums[i].to_bits(),
                sums[j].to_bits(),
                "{:?} and {:?} summed in the same order",
                orders[i],
                orders[j]
            );
        }
    }
    assert!(SumOrder::Forward.explicit_dot(&a, &b).is_none());
    assert!(SumOrder::Reversed.explicit_dot(&a, &b).is_none());
}

/// Every order has its own fingerprint, and the default one adds nothing to the table's.
#[test]
fn every_sum_order_has_its_own_fingerprint_and_forward_adds_none() {
    let plain = Emulation::uniform(LinearEmu::F32, Round::None);
    let prints: Vec<String> = SumOrder::ALL
        .iter()
        .map(|&o| plain.clone().with_sum_order(o).fingerprint())
        .collect();
    let mut distinct = prints.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), SumOrder::ALL.len());
    assert_eq!(SumOrder::ALL[0], SumOrder::Forward);
    assert_eq!(prints[0], plain.fingerprint());
    assert!(!prints[0].contains("sum_order"));
    for p in &prints[1..] {
        assert!(p.contains("sum_order"), "{p}");
    }
}

/// `pairwise` against a plain recursive tree: on a power-of-two length they are one tree, on
/// any other length the leftover blocks add smallest first, which these cases pin.
#[test]
fn the_iterative_pairwise_sum_is_the_documented_tree() {
    fn tree(p: &[f32]) -> f32 {
        match p.len() {
            0 => 0.0,
            1 => p[0],
            n => tree(&p[..n / 2]) + tree(&p[n / 2..]),
        }
    }
    let mut lcg = rngr::Lcg32::new(7);
    let mut next = || (lcg.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
    let ones = |n: usize| vec![1f32; n];
    for n in [0usize, 1, 2, 4, 64, 1024] {
        let a: Vec<f32> = (0..n).map(|_| next() * 1000.0).collect();
        let want = tree(&a);
        let got = SumOrder::Pairwise.explicit_dot(&a, &ones(n)).unwrap();
        assert_eq!(got.to_bits(), want.to_bits(), "n = {n}");
    }
    // [big, 1, 1]: the block {big, 1} is big (the 1 is absorbed), then + the lone 1 is big
    // again; the other grouping, big + (1 + 1), would be big + 2.
    let big = 16_777_216f32;
    assert_eq!(
        SumOrder::Pairwise.explicit_dot(&[big, 1.0, 1.0], &ones(3)),
        Some(big)
    );
    // [1, big, 1, 1, 1]: the block of four is (1 + big) + (1 + 1) = big + 2, then the lone 1
    // makes a tie between big + 2 and big + 4 that rounds to the even one.
    assert_eq!(
        SumOrder::Pairwise.explicit_dot(&[1.0, big, 1.0, 1.0, 1.0], &ones(5)),
        Some(big + 4.0)
    );
}

/// Small hand-computed cases pin each order's shape: with the magnitudes chosen so f32
/// absorbs the small terms, only the right grouping returns the right value.
#[test]
fn each_explicit_order_groups_its_terms_as_documented() {
    let big = 16_777_216f32; // 2^24: adding 1.0 to it is absorbed in f32
    let ones = |n: usize| vec![1f32; n];
    // Pairwise of [big, 1, 1, 1]: (big + 1) + (1 + 1) = big + 2 (the pair's 2 survives);
    // sequential gives big.
    let a = [big, 1.0, 1.0, 1.0];
    assert_eq!(
        SumOrder::Pairwise.explicit_dot(&a, &ones(4)),
        Some(big + 2.0)
    );
    // Strided8 over [1 x 7, big, 1 x 8]: every lane holds two ones except lane 7, whose
    // second one is absorbed into big; the left-to-right lane sum is 14 + big. A sequential
    // sum reaches big after 7 and ends elsewhere.
    let mut a = vec![1f32; 7];
    a.push(big);
    a.extend(ones(8));
    assert_eq!(
        SumOrder::Strided8.explicit_dot(&a, &ones(16)),
        Some(big + 14.0)
    );
    // Blocked32 of [big, 1 x 63]: block 0 = big (31 ones absorbed), block 1 = 32.
    let mut a = vec![big];
    a.extend(ones(63));
    assert_eq!(
        SumOrder::Blocked32.explicit_dot(&a, &ones(64)),
        Some(big + 32.0)
    );
    // LaneTree64 of 64 sub-blocks of ones: each lane holds 32, the tree makes 64 * 32.
    assert_eq!(
        SumOrder::LaneTree64.explicit_dot(&ones(64 * 32), &ones(64 * 32)),
        Some(2048.0)
    );
}

/// Every field a table's fingerprint must tell apart: each case changes one thing about the
/// report the table is made from, and the fingerprint must change with it; the accumulator
/// is the one thing a Linear declares that the table does not hold, so it must not.
#[test]
fn two_tables_have_two_fingerprints_and_one_table_has_one() {
    let f16 = linear(Act::F16, Weight::F16 { exact: false });
    let attn = |q: Round| Precision::Attention {
        q,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };
    /// One op of each role: a Linear, a KV store (`src` rounded), an attention (`q` rounded)
    /// and, when `known_only` names an index, a KV store that rounds nothing, which the table
    /// only knows.
    struct Spec {
        linear: Precision,
        phase: Phase,
        graph: u64,
        index: u32,
        part: Part,
        src: Round,
        q: Round,
        known_only: Option<u32>,
    }
    let base = || Spec {
        linear: f16,
        phase: Phase::Decode,
        graph: 7,
        index: 3,
        part: Part::Whole,
        src: Round::F16,
        q: Round::F16,
        known_only: None,
    };
    let table = |sp: Spec| {
        let at = |t: DispatchTag| DispatchTag {
            graph: sp.graph,
            ..t
        };
        let mut tags = vec![
            at(tag(
                sp.phase,
                OpRole::Linear,
                "Linear",
                sp.index,
                sp.part,
                Some(sp.linear),
                None,
            )),
            at(tag(
                sp.phase,
                OpRole::KvWrite,
                "WriteKv",
                9,
                Part::Whole,
                None,
                Some(Rounds::Kv {
                    src: sp.src,
                    dst: DType::Q4_0,
                }),
            )),
            at(tag(
                sp.phase,
                OpRole::Attention,
                "Attention",
                10,
                Part::Whole,
                Some(attn(sp.q)),
                None,
            )),
        ];
        if let Some(index) = sp.known_only {
            tags.push(at(tag(
                sp.phase,
                OpRole::KvWrite,
                "WriteKv",
                index,
                Part::Whole,
                None,
                None,
            )));
        }
        Emulation::from_report(&report(&tags)).unwrap()
    };
    let reference = table(base()).fingerprint();
    assert_eq!(
        reference,
        table(base()).fingerprint(),
        "one table, one fingerprint"
    );
    let other = |what: &str, e: Emulation| {
        assert_ne!(reference, e.fingerprint(), "{what}");
    };
    other(
        "an activation type",
        table(Spec {
            linear: linear(Act::Bf16, Weight::F16 { exact: false }),
            ..base()
        }),
    );
    other(
        "a weight rounding",
        table(Spec {
            linear: linear(Act::F16, Weight::Widened),
            ..base()
        }),
    );
    other("an op index", table(Spec { index: 4, ..base() }));
    other(
        "a part",
        table(Spec {
            part: Part::Router,
            ..base()
        }),
    );
    other(
        "a phase",
        table(Spec {
            phase: Phase::Prefill,
            ..base()
        }),
    );
    other("a graph id", table(Spec { graph: 8, ..base() }));
    other(
        "a KV source rounding",
        table(Spec {
            src: Round::Bf16,
            ..base()
        }),
    );
    other(
        "an attention op's declaration",
        table(Spec {
            q: Round::None,
            ..base()
        }),
    );
    other(
        "an op the table only knows",
        table(Spec {
            known_only: Some(11),
            ..base()
        }),
    );
    assert_eq!(
        reference,
        table(Spec {
            linear: Precision::Linear {
                act: Act::F16,
                weight: Weight::F16 { exact: false },
                acc: Acc::I32,
            },
            ..base()
        })
        .fingerprint(),
        "the accumulator is not a rounding the table applies"
    );

    let uniform = |f: fn(Part) -> LinearEmu| Emulation::uniform_by_part(f, Round::None);
    let f16_act = LinearEmu {
        act: ActEmu::Round(Round::F16),
        ..LinearEmu::F32
    };
    let plain = uniform(|_| LinearEmu::F32);
    other("a uniform table", plain.clone());
    assert_eq!(
        plain.fingerprint(),
        uniform(|_| LinearEmu::F32).fingerprint()
    );
    for part in PARTS {
        let moved = Emulation::uniform_by_part(
            |p| {
                if p == part { f16_act } else { LinearEmu::F32 }
            },
            Round::None,
        );
        assert_ne!(plain.fingerprint(), moved.fingerprint(), "uniform {part:?}");
    }
    assert_ne!(
        plain.fingerprint(),
        Emulation::uniform(LinearEmu::F32, Round::Bf16).fingerprint(),
        "a uniform KV source"
    );
    assert_ne!(
        plain.fingerprint(),
        plain.clone().with_attention(AttnEmu::F32).fingerprint(),
        "a uniform attention"
    );
}

#[test]
fn a_weight_rounding_the_expert_decode_skips_is_refused() {
    for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
        let e = Emulation::uniform_by_part(
            |p| LinearEmu {
                act: ActEmu::None,
                weight: if p == part { Round::Bf16 } else { Round::None },
                min: MinSum::None,
            },
            Round::None,
        );
        let err = run_moe(Some(e), &[], F32_FUSED)
            .expect_err("a weight rounding")
            .to_string();
        assert!(
            err.contains("does not emulate a weight rounding"),
            "{part:?}: {err}"
        );
    }
    run_moe(
        Some(Emulation::uniform(LinearEmu::F32, Round::None)),
        &[],
        F32_FUSED,
    )
    .expect("f32");
}

#[test]
fn an_identity_emulation_is_recognised() {
    assert!(LinearEmu::F32.is_identity(DType::Q4K));
    let sim = ActSim {
        block: 256,
        keep: 0,
        ratio: 0,
        qmax: 127,
        split: false,
        sub: 0,
        emax: 0,
    };
    let cand = LinearEmu {
        act: ActEmu::Candidate {
            q8: sim,
            q8_32: sim,
        },
        weight: Round::None,
        min: MinSum::None,
    };
    assert!(
        cand.is_identity(DType::F16),
        "a candidate leaves float weights alone"
    );
    assert!(!cand.is_identity(DType::Q4K));
    let half = LinearEmu {
        act: ActEmu::None,
        weight: Round::F16,
        min: MinSum::None,
    };
    assert!(!half.is_identity(DType::F32));
}

/// `PLAIN` int8 activations whose min term is taken as `min`.
fn int8_min(min: MinSum) -> LinearEmu {
    LinearEmu {
        act: ActEmu::Int8(PLAIN),
        weight: Round::None,
        min,
    }
}

#[test]
#[should_panic(expected = "bytes, not")]
fn a_min_term_over_a_cut_weight_row_is_refused() {
    let (qpb, bpb) = infr_core::decode_spec::block_layout(DType::Q4K);
    add_min_term(DType::Q4K, &vec![0; bpb - 1], qpb, &[0.0; 8], &mut [0.0]);
}

#[test]
#[should_panic(expected = "bytes, not")]
fn a_min_term_over_an_overlong_weight_row_is_refused() {
    let (qpb, bpb) = infr_core::decode_spec::block_layout(DType::Q4K);
    add_min_term(DType::Q4K, &vec![0; bpb * 2], qpb, &[0.0; 8], &mut [0.0]);
}

/// `w`, one weight row of `in_f` elements in the min-carrying format `dt`, dotted against
/// GPU int8 activations by the emulation, against the kernel's sum taken in f64 from the
/// format's factored parts: per 16-element run `(d·sc)·Σ code·(dact·qa)`, plus each block's
/// minimum times the stored block sum. Returns the emulation's error and how far the decoded
/// sum alone would sit from the kernel's, both relative to the sum of the terms' magnitudes
/// (what an f32 sum's rounding scales with).
fn min_term_against_the_kernel(dt: DType, w: &[u8], in_f: usize) -> (f64, f64) {
    let x: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.731).sin() * 3.3).collect();
    let emu = int8_min(MinSum::Stored);
    let xd = emu.activations(dt, in_f, &x).unwrap().unwrap();
    let corr = emu.min_corrections(dt, in_f, &x).unwrap().unwrap();
    let wf = crate::bytes_to_f32(w, dt);
    let decoded: f32 = wf.iter().zip(&xd).map(|(a, b)| a * b).sum();
    let mut got = [decoded];
    add_min_term(dt, w, in_f, &corr, &mut got);
    let q = emulate::quantize(PLAIN, &x).unwrap();
    let (qpb, bpb) = infr_core::decode_spec::block_layout(dt);
    let (mut want, mut size) = (0f64, 0f64);
    for (b, blk) in w.chunks(bpb).enumerate() {
        let mut codes = vec![0u8; qpb];
        let mut scm = vec![0i16; qpb / 16 * 2];
        let [d, dmin] = infr_gguf::dequant::factor_block(dt, blk, &mut codes, &mut scm);
        for (run, sm) in scm.chunks(2).enumerate() {
            let scale = f64::from(d.to_f32() * f32::from(sm[0]));
            #[expect(
                clippy::needless_range_loop,
                reason = "`e` also places the element in the whole row"
            )]
            for e in run * 16..run * 16 + 16 {
                let i = b * qpb + e;
                let a = f64::from(q.dact[i / 32]) * f64::from(q.codes[i]);
                let t = scale * f64::from(codes[e]) * a;
                want += t;
                size += t.abs();
            }
            // A 32-element block's minimum, once: its second run carries the same.
            if run % 2 == 0 {
                let min = f64::from(dmin.to_f32() * f32::from(sm[1]));
                let t = min * f64::from(q.sact[(b * qpb + run * 16) / 32]);
                want += t;
                size += t.abs();
            }
        }
    }
    (
        (f64::from(got[0]) - want).abs() / size,
        (f64::from(decoded) - want).abs() / size,
    )
}

/// A min-carrying weight row's dot against GPU int8 activations is the kernel's: the minimum
/// times the stored block sum, which is the integer code sum on the scale and so the sum of the
/// decoded activations. Q4_1 is built by hand, Q4_K and Q5_K synthesized.
#[test]
fn a_min_term_reads_the_stored_block_sum() {
    let (d, mins) = (0.5f32, [-3.0f32, -2.0]);
    let mut q4_1 = Vec::new();
    for m in mins {
        q4_1.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        q4_1.extend_from_slice(&half::f16::from_f32(m).to_le_bytes());
        q4_1.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    }
    let cases = [
        (DType::Q4_1, q4_1, 64),
        (
            DType::Q4K,
            infr_testkit::synth_weight(DType::Q4K, 512, 7),
            512,
        ),
        (
            DType::Q5K,
            infr_testkit::synth_weight(DType::Q5K, 512, 7),
            512,
        ),
    ];
    for (dt, w, in_f) in cases {
        let (err, decoded) = min_term_against_the_kernel(dt, &w, in_f);
        // An f32 sum of these terms rounds by a few ulp of their size.
        assert!(err <= 1e-6, "{dt:?}: {err:e} from the kernel's sum");
        assert!(
            decoded <= 1e-6,
            "{dt:?}: the decoded sum is {decoded:e} from the kernel's, the stored one {err:e}"
        );
    }
}

#[test]
fn a_stored_min_sum_changes_only_a_format_with_a_block_minimum() {
    let x = vec![0.5f32; 256];
    let stored = int8_min(MinSum::Stored);
    assert!(
        stored
            .min_corrections(DType::Q4_1, 256, &x)
            .unwrap()
            .is_some()
    );
    // Q2_K's minimum changes every 16 elements and its kernels sum the codes, the decoded
    // sum; the other formats have none.
    for dt in [DType::Q2K, DType::Q3K, DType::Q6K, DType::Q8_0, DType::Q4_0] {
        assert_eq!(stored.min_corrections(dt, 256, &x), Ok(None), "{dt:?}");
    }
    assert_eq!(
        int8_min(MinSum::None).min_corrections(DType::Q4_1, 256, &x),
        Ok(None)
    );
    let row = LinearEmu {
        act: ActEmu::Int8(Int8Quant {
            block: Int8Block::Row,
            ..PLAIN
        }),
        ..stored
    };
    let err = row.min_corrections(DType::Q4_1, 256, &x).unwrap_err();
    assert!(err.contains("stores no block sum"), "{err}");
    assert!(!stored.is_identity(DType::F32));
}

/// Each part of a routed-expert FFN over Q4_1 weights may take its min term from the stored
/// block sum or from the decoded activations: the sums are one, in the router, the gate and up
/// GEMMs and the down GEMMs.
#[test]
fn every_part_of_a_routed_expert_ffn_reads_the_stored_block_sum() {
    let q4_1 = Banks {
        router: DType::Q4_1,
        gate: DType::Q4_1,
        up: Some(DType::Q4_1),
        down: DType::Q4_1,
    };
    let decoded = run_moe(
        Some(Emulation::uniform(int8_min(MinSum::None), Round::None)),
        &[],
        q4_1,
    )
    .unwrap();
    let moved: Vec<Part> = [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown]
        .into_iter()
        .filter(|&part| {
            let e = Emulation::uniform_by_part(
                |p| {
                    int8_min(if p == part {
                        MinSum::Stored
                    } else {
                        MinSum::None
                    })
                },
                Round::None,
            );
            run_moe(Some(e), &[], q4_1).unwrap() != decoded
        })
        .collect();
    assert!(
        moved.is_empty(),
        "the stored sum differs from the decoded one in {moved:?}"
    );
}

/// A split gate/up pair of two formats is two GEMMs under one declaration (the part's): the
/// stored sum, taken by the GEMM of a format with a block minimum, is not refused by the other,
/// and it is the decoded sum.
#[test]
fn a_split_gate_and_up_of_two_formats_run_under_one_declaration() {
    for (gate, up) in [
        (DType::Q4K, DType::Q6K),
        (DType::Q4_1, DType::Q8_0),
        (DType::Q2K, DType::Q3K),
    ] {
        let banks = Banks {
            router: DType::F32,
            gate,
            up: Some(up),
            down: DType::F32,
        };
        let gate_up = |min| {
            Emulation::uniform_by_part(
                |p| {
                    if p == Part::ExpertsGateUp {
                        int8_min(min)
                    } else {
                        LinearEmu::F32
                    }
                },
                Round::None,
            )
        };
        let stored = run_moe(Some(gate_up(MinSum::Stored)), &[], banks)
            .unwrap_or_else(|e| panic!("{gate:?} gate, {up:?} up: {e}"));
        let decoded = run_moe(Some(gate_up(MinSum::None)), &[], banks).unwrap();
        assert_eq!(stored, decoded, "{gate:?} gate, {up:?} up");
    }
}

/// A dispatch of the attention at op 6, with `kv` the KV format it read.
fn attn_tag(
    prec: Option<Precision>,
    rounds: Option<Rounds>,
    kv: DType,
    kernel: &'static str,
) -> DispatchTag {
    DispatchTag {
        kv: Some(kv),
        kernel,
        ..tag(
            Phase::Prefill,
            OpRole::Attention,
            "Attention",
            6,
            Part::Whole,
            prec,
            rounds,
        )
    }
}

fn attn(k: KvRead, p: Round, kv_tile: Option<u32>) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k,
        v: KvRead::Stored,
        s: Round::None,
        p,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile,
        kv_tile_aligned: false,
    }
}

/// An attention op's table entry follows its declaration and the roundings its other
/// dispatches wrote, and an op that declared two precisions is refused.
#[test]
fn an_attention_op_is_emulated_as_declared() {
    let flash = attn(KvRead::F16Inline, Round::F16, Some(64));
    let r = report(&[attn_tag(Some(flash), None, DType::Q8_0, "attn_flash")]);
    let e = Emulation::from_report(&r).unwrap();
    assert_eq!(
        e.attention(Phase::Prefill, 7, 0, 6),
        Some(AttnEmu {
            q: Round::F16,
            k: Round::F16,
            p: Round::F16,
            kv_tile: Some(64),
            ..AttnEmu::F32
        })
    );
    // The dequantize prepass's scratch rounds the side that reads it as stored.
    let r = report(&[
        attn_tag(
            Some(attn(KvRead::Stored, Round::None, None)),
            None,
            DType::Q8_0,
            "attn_kv",
        ),
        attn_tag(None, Some(Rounds::KvDequantF16), DType::Q8_0, "dequant"),
    ]);
    let a = Emulation::from_report(&r)
        .unwrap()
        .attention(Phase::Prefill, 7, 0, 6)
        .unwrap();
    assert_eq!((a.k, a.v), (Round::F16, Round::F16));
    // Two precisions in one op across a merged report.
    let r = report(&[
        attn_tag(
            Some(attn(KvRead::Stored, Round::None, None)),
            None,
            DType::F16,
            "a",
        ),
        attn_tag(Some(flash), None, DType::F16, "b"),
    ]);
    let err = Emulation::from_report(&r).unwrap_err();
    assert!(matches!(err, Refusal::Conflicted(_)), "{err}");
    // A graph the report filed no attention in has no entry.
    let e =
        Emulation::from_report(&report(&[attn_tag(Some(flash), None, DType::F16, "a")])).unwrap();
    assert_eq!(e.attention(Phase::Decode, 7, 0, 6), None);
}

/// A multi-head latent attention op declaring a rounding is refused when the table is built.
#[test]
fn an_mla_op_declaring_a_rounding_is_refused() {
    let mla = |p| DispatchTag {
        op: "Mla",
        ..attn_tag(Some(p), None, DType::F16, "mla")
    };
    let f32s = Precision::Attention {
        q: Round::None,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    };
    let e = Emulation::from_report(&report(&[mla(f32s)])).unwrap();
    assert_eq!(e.attention(Phase::Prefill, 7, 0, 6), Some(AttnEmu::F32));
    let err = Emulation::from_report(&report(&[mla(attn(KvRead::Stored, Round::F16, None))]))
        .unwrap_err();
    assert!(
        matches!(&err, Refusal::Unsupported { why, .. } if why.contains("Mla")),
        "{err}"
    );
}

/// An exempt f32 router (`OpRole::Router` on `Op::MoeRoute` or `Part::Router` of `Op::MoeFfn`)
/// is emulated as `LinearEmu::F32`, while a router declared int8 conflicts and is refused.
#[test]
fn router_role_emulates_f32_and_refuses_int8_router_conflict() {
    let f32_w = linear(Act::F32, Weight::F32);
    let int8 = linear(
        Act::Int8 {
            quant: PLAIN,
            fused: false,
        },
        Weight::Int8Codes {
            min: MinSum::Stored,
        },
    );
    let router_tag = DispatchTag {
        router_row: true,
        kernel: "native_gemv_f32_v4",
        ..tag(
            Phase::Prefill,
            OpRole::Router,
            "MoeRoute",
            2,
            Part::Whole,
            Some(f32_w),
            None,
        )
    };
    let moe_router = DispatchTag {
        router_row: true,
        kernel: "native_gemv_f32_v4",
        ..tag(
            Phase::Prefill,
            OpRole::Router,
            "MoeFfn",
            3,
            Part::Router,
            Some(f32_w),
            None,
        )
    };
    let moe_experts = tag(
        Phase::Prefill,
        OpRole::Linear,
        "MoeFfn",
        3,
        Part::ExpertsGateUp,
        Some(int8),
        None,
    );
    let r = report(&[router_tag, moe_router, moe_experts]);
    assert!(!r.prefill.mixed(), "{r}");
    let e = Emulation::from_report(&r).unwrap();
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 2, Part::Whole),
        Some(LinearEmu::F32)
    );
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 3, Part::Router),
        Some(LinearEmu::F32)
    );
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 3, Part::ExpertsGateUp)
            .unwrap()
            .act,
        ActEmu::Int8(PLAIN)
    );

    let bad_router = tag(
        Phase::Prefill,
        OpRole::Router,
        "MoeFfn",
        3,
        Part::Router,
        Some(int8),
        None,
    );
    let r_bad = report(&[bad_router, moe_experts]);
    assert!(matches!(
        Emulation::from_report(&r_bad),
        Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 3, Part::Router)]
    ));
}

/// A dense Linear over an F32-stored weight beside int8 Linears does not mix the phase, and
/// is still emulated as what it computed in, `LinearEmu::F32`.
#[test]
fn an_f32_stored_linear_beside_int8_is_unmixed_and_emulates_f32() {
    let f32_stored = tag(
        Phase::Prefill,
        OpRole::Linear,
        "Linear",
        2,
        Part::Whole,
        Some(linear(Act::F32, Weight::F32)),
        None,
    );
    let int8 = tag(
        Phase::Prefill,
        OpRole::Linear,
        "Linear",
        3,
        Part::Whole,
        Some(linear(
            Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            Weight::Int8Codes {
                min: MinSum::Stored,
            },
        )),
        None,
    );
    let r = report(&[f32_stored, int8]);
    assert!(!r.prefill.mixed(), "{r}");
    let e = Emulation::from_report(&r).unwrap();
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 2, Part::Whole),
        Some(LinearEmu::F32)
    );
    assert_eq!(
        e.linear(Phase::Prefill, 7, 0, 3, Part::Whole).unwrap().act,
        ActEmu::Int8(PLAIN)
    );
}

#[test]
fn data_type_profiles_are_canonical_distinct_and_keep_routers_f32() {
    let mut seen_names = HashSet::new();
    let mut seen_fps = HashSet::new();
    for profile in DataTypeProfile::ALL {
        assert!(
            seen_names.insert(profile.name()),
            "duplicate profile name {}",
            profile.name()
        );
        assert_eq!(DataTypeProfile::from_name(profile.name()), Some(profile));
        assert_eq!(profile.to_string(), profile.name());
        let fp = profile.spec_fingerprint();
        assert!(
            seen_fps.insert(fp.clone()),
            "duplicate spec fingerprint for {}: {fp}",
            profile.name()
        );
        let e = Emulation::for_profile(profile);
        assert_eq!(
            e.linear(Phase::Prefill, 0, 0, 0, Part::Router),
            Some(LinearEmu::F32),
            "{}: router must stay f32",
            profile.name()
        );
        assert_eq!(
            e.router(Phase::Prefill, 0, 0, 0),
            Some(LinearEmu::F32),
            "{}: lone MoeRoute must stay f32",
            profile.name()
        );
        for part in [Part::ExpertsGateUp, Part::ExpertsDown] {
            let l = e.linear(Phase::Prefill, 0, 0, 0, part).unwrap();
            assert_eq!(
                l.weight,
                Round::None,
                "{}: {part:?} must not request weight rounding that moe_emu refuses",
                profile.name()
            );
        }
    }
    assert_eq!(DataTypeProfile::from_name("unknown"), None);
    // F32 profile rounds nothing at all.
    let f32_e = DataTypeProfile::F32.emulation();
    assert_eq!(
        f32_e.linear(Phase::Prefill, 0, 0, 0, Part::Whole),
        Some(LinearEmu::F32)
    );
    assert_eq!(f32_e.attention(Phase::Prefill, 0, 0, 0), Some(AttnEmu::F32));
    assert_eq!(f32_e.kv_source(Phase::Prefill, 0, 0, 0), Round::None);
    assert_eq!(DataTypeProfile::F32.kv_dtype(), None);
    // KV8 profile rounds KV source to f16 and overrides KV storage to q8_0.
    let kv8 = DataTypeProfile::Kv8.emulation();
    assert_eq!(kv8.kv_source(Phase::Prefill, 0, 0, 0), Round::F16);
    assert_eq!(
        DataTypeProfile::Kv8.kv_dtype(),
        Some((DType::Q8_0, DType::Q8_0))
    );
    let a = kv8.attention(Phase::Prefill, 0, 0, 0).unwrap();
    assert_eq!((a.q, a.k, a.v), (Round::F16, Round::F16, Round::F16));
}

/// The table and the backend both key a canvas step by its own phase: a graph filed there runs
/// as filed, and is refused in either other phase.
#[test]
fn a_canvas_step_is_emulated_under_its_own_phase() {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::Op;
    use infr_core::tensor::TensorDesc;
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, 8], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![8, 8], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, 8], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: 1,
        in_f: 8,
        out_f: 8,
        w_off: 0,
    });
    let t = DispatchTag {
        graph: infr_core::precision::graph_id(&g),
        index: 0,
        ..tag(
            Phase::Denoise,
            OpRole::Linear,
            "Linear",
            0,
            Part::Whole,
            Some(linear(Act::F32, Weight::Widened)),
            None,
        )
    };
    let table = Emulation::from_report(&PrecisionReport::from_tags([&t], [], &[]))
        .unwrap_or_else(|r| panic!("{r}"));
    let be = crate::CpuBackend::reference_emulating(
        std::sync::Arc::new(infr_core::config::Config::default()),
        std::sync::Arc::new(table),
        false,
        false,
    );
    let buf = |n: usize| be.alloc(n * 4, BufferUsage::Activations).unwrap();
    let (xb, wb, yb) = (buf(8), buf(64), buf(8));
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(yi, yb.as_ref());
    let plan = be.compile(&g).unwrap();
    for phase in [Phase::Prefill, Phase::Decode] {
        be.op_phase(phase);
        be.execute(plan.as_ref(), &bind)
            .expect_err("filed under another phase");
    }
    be.op_phase(Phase::Denoise);
    be.execute(plan.as_ref(), &bind)
        .unwrap_or_else(|e| panic!("{e}"));
}

/// `Act::F16RowScaled` converts to `ActEmu::F16RowScaled` with its own fingerprint, matches
/// `Act::F16` bit for bit on normal rows (`amax <= 65504.0`), and keeps loud `1e5` rows finite.
#[test]
fn row_scaled_f16_activations_match_f16_when_quiet_and_stay_finite_when_loud() {
    use infr_core::backend::{Backend, Bindings, BufferUsage};
    use infr_core::graph::Op;
    use infr_core::tensor::TensorDesc;
    let (m, in_f, out_f) = (2usize, 64usize, 8usize);
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
    let yi = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let gid = graph_id(&g);
    let table = |act: Act| {
        let t = DispatchTag {
            graph: gid,
            index: 0,
            ..tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                0,
                Part::Whole,
                Some(linear(act, Weight::Widened)),
                None,
            )
        };
        Emulation::from_report(&report(&[t])).unwrap_or_else(|r| panic!("{r}"))
    };
    let plain_table = table(Act::F16);
    let scaled_table = table(Act::F16RowScaled);
    assert_eq!(
        scaled_table
            .linear(Phase::Prefill, gid, 0, 0, Part::Whole)
            .map(|l| l.act),
        Some(ActEmu::F16RowScaled)
    );
    assert_ne!(scaled_table.fingerprint(), plain_table.fingerprint());

    let run = |emu: Emulation, x_vals: &[f32]| -> Vec<f32> {
        let be = crate::CpuBackend::reference_emulating(
            std::sync::Arc::new(infr_core::config::Config::default()),
            std::sync::Arc::new(emu),
            false,
            false,
        );
        let upload = |v: &[f32], usage| {
            let b = be.alloc(v.len() * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let w: Vec<f32> = (0..out_f * in_f)
            .map(|i| (i as f32 * 0.11).cos() * 0.25)
            .collect();
        let xb = upload(x_vals, BufferUsage::Activations);
        let wb = upload(&w, BufferUsage::Weights);
        let yb = be.alloc(m * out_f * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(wi, wb.as_ref());
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        be.op_phase(Phase::Prefill);
        be.execute(plan.as_ref(), &bind).unwrap();
        let mut out = vec![0u8; m * out_f * 4];
        be.download(yb.as_ref(), &mut out).unwrap();
        bytemuck::cast_slice::<u8, f32>(&out).to_vec()
    };

    // Row 0 is quiet (amax <= 65504), row 1 is loud (1e5 / -1e5).
    let quiet: Vec<f32> = (0..m * in_f)
        .map(|i| (i as f32 * 0.37).sin() * 100.0)
        .collect();
    let q_plain = run(plain_table.clone(), &quiet);
    let q_scaled = run(scaled_table.clone(), &quiet);
    assert_eq!(
        q_plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        q_scaled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );

    let mut mixed = quiet.clone();
    mixed[in_f] = 1.0e5;
    mixed[in_f + 1] = -1.0e5;
    let m_plain = run(plain_table, &mixed);
    let m_scaled = run(scaled_table, &mixed);
    let m_f32 = run(table(Act::F32), &mixed);
    // Row 0 remains bit-identical to plain f16, while row 1 overflows under plain f16 and
    // stays finite and close to f32 under row scaling.
    assert_eq!(
        m_plain[..out_f]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        m_scaled[..out_f]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
    );
    assert!(
        m_plain[out_f..].iter().any(|v| !v.is_finite()),
        "{m_plain:?}"
    );
    assert!(
        m_scaled[out_f..].iter().all(|v| v.is_finite()),
        "{m_scaled:?}"
    );
    for (&got, &ref_v) in m_scaled[out_f..].iter().zip(&m_f32[out_f..]) {
        assert!(
            (got - ref_v).abs() <= ref_v.abs() * 1e-2 + 1.0,
            "got {got} against f32 {ref_v}"
        );
    }
}
