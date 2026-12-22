use super::super::{Emulation, LinearEmu, SumOrder};
use infr_core::DType;
use infr_core::backend::{Backend, Bindings, BufferUsage};
use infr_core::emulate::order::{
    BlockSum, Form, HalfFused, Int8Order, Lanes, ReduceOrder, Term, block_terms, decode,
    int8_dot_in_form,
};
use infr_core::emulate::{BLOCK, quantize_summing};
use infr_core::graph::{Graph, Op};
use infr_core::precision::{
    Acc, Act, DispatchTag, GraphForwards, Int8Block, Int8Quant, Int8Variant, MinSum, OpRole, Part,
    Phase, Precision, PrecisionReport, QRound, Round, ScaleType, Weight, graph_id,
};
use infr_core::tensor::TensorDesc;

const PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// Activation rows, and an odd count of outputs.
const M: usize = 3;
const OUT_F: usize = 7;

/// The formats with a modelled int8 order, each with a width past either lane count in blocks and
/// no multiple of it, and the term and form RADV on RDNA2 declares for it.
fn formats() -> [(DType, usize, Term, Form); 7] {
    use Term::{HalvesThenScale as Halves, ScaledThenMinusMin as Scaled};
    let halves = Form::Halves {
        inner: HalfFused::Second,
        outer_fused: true,
    };
    [
        (DType::Q4_0, 67 * BLOCK, Scaled, Form::MinAfterDotFused),
        (DType::Q5_0, 67 * BLOCK, Scaled, Form::MinAfterDotFused),
        (DType::Q8_0, 67 * BLOCK, Scaled, Form::MinAfterDotFused),
        (DType::Q4K, 72 * BLOCK, Scaled, Form::MinAfterBothFused),
        (DType::Q6K, 72 * BLOCK, Halves, halves),
        (DType::Q2_0, 66 * BLOCK, Scaled, Form::MinAfterDotFused),
        (DType::Pq2_0, 68 * BLOCK, Scaled, Form::MinAfterDotFused),
    ]
}

fn order(lanes: usize, term: Term, form: Form, block_sum: BlockSum) -> ReduceOrder {
    ReduceOrder::Int8Lanes {
        order: Int8Order {
            lanes: Lanes::Strided(lanes),
            term,
        },
        form,
        block_sum,
    }
}

/// Activations that are no quantizer's fixed points, spread over two decades.
fn activations(in_f: usize) -> Vec<f32> {
    (0..M * in_f)
        .map(|i| (i as f32 * 0.37).sin() / (1 + i / BLOCK % 5 * 13) as f32)
        .collect()
}

fn weight(dt: DType, in_f: usize) -> Vec<u8> {
    infr_testkit::synth_weight(dt, OUT_F * in_f, 0x5ca1e)
}

/// A dispatch a test's report files: the forward, the kernel, and the order it declared.
type Filed = (u32, &'static str, Option<ReduceOrder>);

/// One int8 `Op::Linear` on an emulated reference whose table is filed from `filed`, each a
/// kernel that declared the int8 precision and the order given, in the forward given, of the
/// `counted` forwards the report says the run executed; run that many times in `sum_order`,
/// each forward's output in turn.
fn run_forwards(
    cfg: infr_core::config::Config,
    dt: DType,
    x: &[f32],
    w: &[u8],
    filed: &[Filed],
    counted: Option<GraphForwards>,
    sum_order: SumOrder,
) -> infr_core::error::Result<Vec<Vec<u32>>> {
    let in_f = x.len() / M;
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![M, in_f], DType::F32));
    let wi = g.weight(TensorDesc::new(vec![OUT_F, in_f], dt));
    let yi = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
    g.push(Op::Linear {
        x: xi,
        weight: wi,
        dst: yi,
        m: M as u32,
        in_f: in_f as u32,
        out_f: OUT_F as u32,
        w_off: 0,
    });
    let tags: Vec<(u32, DispatchTag)> = filed
        .iter()
        .map(|&(forward, kernel, order)| (forward, int8_tag(graph_id(&g), kernel, order)))
        .collect();
    let forwards = counted.as_ref().map_or(1, |f| f.run);
    let report = PrecisionReport::from_forward_tags(
        tags.iter().map(|(forward, tag)| (*forward, tag)),
        counted.map(|f| (Phase::Prefill, graph_id(&g), f)),
        &[],
        &[],
    );
    let emulation = Emulation::from_report(&report)
        .unwrap_or_else(|r| panic!("{r}"))
        .with_sum_order(sum_order);
    let be = crate::CpuBackend::reference_emulating(
        std::sync::Arc::new(cfg),
        std::sync::Arc::new(emulation),
        false,
        false,
        false,
    );
    let upload = |bytes: &[u8], usage| {
        let b = be.alloc(bytes.len(), usage).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = upload(bytemuck::cast_slice(x), BufferUsage::Activations);
    let wb = upload(w, BufferUsage::Weights);
    let yb = be.alloc(M * OUT_F * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(wi, wb.as_ref());
    bind.bind(yi, yb.as_ref());
    let plan = be.compile(&g).unwrap();
    be.op_phase(Phase::Prefill);
    (0..forwards)
        .map(|_| {
            be.execute(plan.as_ref(), &bind)?;
            let mut out = vec![0u8; M * OUT_F * 4];
            be.download(yb.as_ref(), &mut out)?;
            Ok(bytemuck::cast_slice::<u8, f32>(&out)
                .iter()
                .map(|v| v.to_bits())
                .collect())
        })
        .collect()
}

/// The dispatch of `kernel`, an int8 one over a min-carrying weight declaring `order`, for the
/// Linear at index 0 of `graph`.
fn int8_tag(graph: u64, kernel: &'static str, order: Option<ReduceOrder>) -> DispatchTag {
    DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Linear,
        op: "Linear",
        graph,
        index: 0,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act: Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            weight: Weight::Int8Codes {
                min: MinSum::Stored,
            },
            acc: Acc::F32,
        }),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order,
    }
}

/// [`run_forwards`] of one forward, filed by `kernels`.
fn run(
    dt: DType,
    x: &[f32],
    w: &[u8],
    kernels: &[(&'static str, Option<ReduceOrder>)],
    sum_order: SumOrder,
) -> Vec<u32> {
    let filed: Vec<Filed> = kernels.iter().map(|&(k, o)| (0, k, o)).collect();
    run_forwards(Default::default(), dt, x, w, &filed, None, sum_order)
        .unwrap_or_else(|e| panic!("{e:#}"))
        .remove(0)
}

/// [`run`] with one kernel, in the default sum order.
fn run_one(dt: DType, x: &[f32], w: &[u8], order: Option<ReduceOrder>) -> Vec<u32> {
    run(dt, x, w, &[("a", order)], SumOrder::Forward)
}

/// The evaluator applied to the quantizer's codes and the decoded weight, as bits.
fn evaluated(dt: DType, x: &[f32], w: &[u8], declared: ReduceOrder) -> Vec<u32> {
    let ReduceOrder::Int8Lanes {
        order,
        form,
        block_sum,
    } = declared;
    let in_f = x.len() / M;
    let weights = decode(dt, w);
    let min = (dt == DType::Q4K).then_some(MinSum::Stored);
    x.chunks(in_f)
        .flat_map(|row| {
            let q = quantize_summing(PLAIN, row, block_sum).unwrap();
            weights
                .chunks(in_f / BLOCK)
                .map(|wr| {
                    let terms = block_terms(&q, wr, min).unwrap();
                    int8_dot_in_form(order.lanes, form, &terms).to_bits()
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn a_declared_int8_order_is_computed_bit_for_bit_in_every_format_and_lane_count() {
    for (dt, in_f, term, form) in formats() {
        let (x, w) = (activations(in_f), weight(dt, in_f));
        for lanes in [16, 64] {
            let declared = order(lanes, term, form, BlockSum::SubgroupTree);
            let got = run_one(dt, &x, &w, Some(declared));
            assert_eq!(got, evaluated(dt, &x, &w, declared), "{dt:?} {lanes} lanes");
            assert_ne!(
                got,
                run_one(dt, &x, &w, None),
                "{dt:?} {lanes} lanes: the f32 dot gives the same bits, so this shows nothing"
            );
        }
    }
}

/// A Linear whose kernels did not all declare one order, and every sum order but the default,
/// take the f32 dot an undeclared run takes.
#[test]
fn a_linear_the_order_does_not_cover_keeps_the_f32_dot() {
    for (dt, in_f, term, form) in formats() {
        let (x, w) = (activations(in_f), weight(dt, in_f));
        let [two, four] = [64, 16].map(|lanes| order(lanes, term, form, BlockSum::SubgroupTree));
        let plain = run_one(dt, &x, &w, None);
        for kernels in [
            [("a", Some(two)), ("b", None)],
            [("a", None), ("b", Some(two))],
            [("a", Some(two)), ("b", Some(four))],
        ] {
            let got = run(dt, &x, &w, &kernels, SumOrder::Forward);
            assert_eq!(got, plain, "{dt:?} {kernels:?}");
        }
        let both = [("a", Some(two)), ("b", Some(two))];
        assert_eq!(
            run(dt, &x, &w, &both, SumOrder::Forward),
            evaluated(dt, &x, &w, two),
            "{dt:?}: two kernels of one order"
        );
        for sum_order in SumOrder::ALL.into_iter().skip(1) {
            assert_eq!(
                run(dt, &x, &w, &[("a", Some(two))], sum_order),
                run(dt, &x, &w, &[("a", None)], sum_order),
                "{dt:?} {sum_order:?}"
            );
        }
    }
}

/// A report that keeps an op forward by forward computes each forward as that forward's kernels
/// declared: in the order where one was filed, the f32 dot where none was, and a replayed
/// forward as the last one before it that filed.
#[test]
fn each_forward_is_computed_as_its_own_kernels_declared() {
    let (dt, in_f, term, form) = formats()[3];
    let (x, w) = (activations(in_f), weight(dt, in_f));
    let declared = order(64, term, form, BlockSum::SubgroupTree);
    let ordered = run_one(dt, &x, &w, Some(declared));
    let plain = run_one(dt, &x, &w, None);
    assert_ne!(ordered, plain);
    for (first, second) in [(Some(declared), None), (None, Some(declared))] {
        let got = run_forwards(
            Default::default(),
            dt,
            &x,
            &w,
            &[(0, "a", first), (1, "a", second)],
            Some(GraphForwards {
                run: 3,
                replayed: vec![2],
            }),
            SumOrder::Forward,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let want = [first, second, second].map(|o| {
            if o.is_some() {
                ordered.clone()
            } else {
                plain.clone()
            }
        });
        assert_eq!(got, want, "{first:?}, then {second:?}");
    }
}

/// An order whose form has not the weight format's count of scales is refused: computed, it
/// would drop Q6_K's second scale, or Q4_K's minimum.
#[test]
fn a_form_that_does_not_fit_the_weight_format_is_refused() {
    let formats = formats();
    let (halves_term, halves) = (formats[4].2, formats[4].3);
    for (dt, in_f, term, form) in [
        (DType::Q4K, formats[3].1, halves_term, halves),
        (DType::Q6K, formats[4].1, formats[3].2, formats[3].3),
        (DType::Q8_0, formats[2].1, halves_term, halves),
    ] {
        let (x, w) = (activations(in_f), weight(dt, in_f));
        let declared = order(64, term, form, BlockSum::SubgroupTree);
        let err = run_forwards(
            Default::default(),
            dt,
            &x,
            &w,
            &[(0, "a", Some(declared))],
            None,
            SumOrder::Forward,
        )
        .expect_err("a form of another format");
        assert!(
            format!("{err:#}").contains("does not fit"),
            "{dt:?}: {err:#}"
        );
    }
}

/// Blocks whose stored f16 sum differs between element order and the subgroup tree.
fn telling_activations(in_f: usize) -> Vec<f32> {
    let mut state = 0x5ac7_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32 - 0.5
    };
    let mut telling: Vec<f32> = Vec::new();
    for _ in 0..1_000_000 {
        let blk: [f32; BLOCK] = std::array::from_fn(|_| next());
        let sum = |order| quantize_summing(PLAIN, &blk, order).unwrap().sact;
        if sum(BlockSum::Elements) != sum(BlockSum::SubgroupTree) {
            telling.extend_from_slice(&blk);
            if telling.len() == 8 * BLOCK {
                return telling.iter().copied().cycle().take(M * in_f).collect();
            }
        }
    }
    panic!(
        "only {} blocks tell the orders apart",
        telling.len() / BLOCK
    );
}

#[test]
fn the_block_sums_take_the_tree_only_where_it_is_declared() {
    let (dt, in_f, term, form) = formats()[3];
    assert_eq!(dt, DType::Q4K);
    let (x, w) = (telling_activations(in_f), weight(dt, in_f));
    let [elements, tree] = [BlockSum::Elements, BlockSum::SubgroupTree].map(|sum| {
        let declared = order(64, term, form, sum);
        let got = run_one(dt, &x, &w, Some(declared));
        assert_eq!(got, evaluated(dt, &x, &w, declared), "{sum:?}");
        got
    });
    assert_ne!(
        elements, tree,
        "a weight minimum reads the sum, so the orders differ"
    );
}

/// The cache key tells apart a table that computes in an order from one that only files it, and
/// two block sums.
#[test]
fn a_computed_order_keys_the_cache_apart() {
    let (_, _, term, form) = formats()[3];
    let [tree, elements] =
        [BlockSum::SubgroupTree, BlockSum::Elements].map(|sum| order(64, term, form, sum));
    let table = |kernels: &[(&'static str, Option<ReduceOrder>)]| {
        let tags: Vec<DispatchTag> = kernels
            .iter()
            .map(|&(kernel, order)| int8_tag(7, kernel, order))
            .collect();
        Emulation::from_report(&PrecisionReport::from_tags(&tags, &[], &[]))
            .unwrap_or_else(|r| panic!("{r}"))
    };
    let print = |kernels: &[_]| table(kernels).fingerprint();
    let computed = print(&[("a", Some(tree))]);
    let filed = print(&[("a", Some(tree)), ("b", None)]);
    assert!(computed.contains(" computed"), "{computed}");
    assert!(!filed.contains(" computed"), "{filed}");
    assert_ne!(computed, filed);
    assert_ne!(computed, print(&[("a", Some(elements))]));
    // Stripped of what it computes, a table keys as one that only files the order.
    let stripped = table(&[("a", Some(tree))]).without_declared_orders();
    assert!(table(&[("a", Some(tree))]).computes_declared_orders());
    assert!(!stripped.computes_declared_orders());
    assert!(!stripped.fingerprint().contains(" computed"));
    let uniform = || Emulation::uniform(LinearEmu::F32, Round::None);
    let ordered = uniform().with_uniform_order(tree);
    assert_ne!(ordered.fingerprint(), uniform().fingerprint());
    assert_eq!(
        ordered.without_declared_orders().fingerprint(),
        uniform().fingerprint()
    );
}

/// The per-op profile times a `Linear` whichever way it is computed: by the arm an emulated
/// reference picks, by the reference arm, and by the production kernels.
#[test]
fn the_profile_times_every_linear_route() {
    use crate::tests::EXEC_TIMED_OPS;
    let mut cfg = infr_core::config::Config::default();
    cfg.prof.ops = true;
    let (dt, in_f, term, form) = (DType::Q4K, 72 * BLOCK, formats()[3].2, formats()[3].3);
    let (x, w) = (activations(in_f), weight(dt, in_f));
    let timed = |route: &str, run: &dyn Fn()| {
        EXEC_TIMED_OPS.set(Vec::new());
        run();
        let labels = EXEC_TIMED_OPS.take();
        let found = labels.iter().any(|l| l.starts_with("Linear m=3 "));
        (!found).then(|| route.to_string())
    };
    let filed = [(
        0,
        "native_gemm_int8",
        Some(order(8, term, form, BlockSum::SubgroupTree)),
    )];
    let by_backend = |be: crate::CpuBackend| {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![M, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![OUT_F, in_f], dt));
        let yi = g.output(TensorDesc::new(vec![M, OUT_F], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: yi,
            m: M as u32,
            in_f: in_f as u32,
            out_f: OUT_F as u32,
            w_off: 0,
        });
        let xb = be.alloc(M * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(xb.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let wb = be.alloc(w.len(), BufferUsage::Weights).unwrap();
        be.upload(wb.as_ref(), &w).unwrap();
        let yb = be.alloc(M * OUT_F * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref())
            .bind(wi, wb.as_ref())
            .bind(yi, yb.as_ref());
        be.execute(be.compile(&g).unwrap().as_ref(), &bind).unwrap();
    };
    let shared = std::sync::Arc::new(cfg.clone());
    let untimed: Vec<String> = [
        timed("the emulated kernel arm", &|| {
            run_forwards(cfg.clone(), dt, &x, &w, &filed, None, SumOrder::default()).unwrap();
        }),
        timed("the reference arm", &|| {
            by_backend(crate::CpuBackend::reference_with(shared.clone()))
        }),
        timed("the production kernels", &|| {
            by_backend(crate::CpuBackend::new_with(shared.clone()))
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    assert!(untimed.is_empty(), "not in the profile: {untimed:?}");
}
