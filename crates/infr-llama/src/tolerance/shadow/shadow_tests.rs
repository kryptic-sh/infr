use super::ShadowClass::{Bf16Operand, F16Operand, F32, Fp8, Int8, Kv8};
use super::*;
use crate::seam::Routing;
use crate::tolerance::metrics::{RowScore, RunScore};
use crate::tolerance::offsets::OffsetPhase::{Decode, First, Prefill};
use infr_core::DType;
use infr_core::precision::{
    Acc, Act, DispatchTag, Int8Act, Int8Block, Int8Quant, Int8Variant, Math, MathClass, MinSum,
    OpRole, Part, Phase, PhaseMath, Precision, PrecisionReport, QRound, ScaleType, Weight,
};
use infr_cpu::emulation::SumOrder;

fn linear_tag(phase: Phase, index: u32, act: Act, kernel: &'static str) -> DispatchTag {
    DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act,
            weight: match act {
                Act::Int8 { .. } => Weight::Int8Codes {
                    min: MinSum::Stored,
                },
                Act::F16 => Weight::F16 { exact: false },
                _ => Weight::Widened,
            },
            acc: match act {
                Act::Int8 { .. } => Acc::I32,
                _ => Acc::F32,
            },
        }),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    }
}

fn kv_tag(phase: Phase, dt: DType) -> DispatchTag {
    DispatchTag {
        phase,
        role: OpRole::KvWrite,
        op: "WriteKv",
        graph: 1,
        index: 99,
        part: Part::Whole,
        prec: None,
        rounds: None,
        kv: Some(dt),
        kernel: "write_kv",
        router_row: false,
        order: None,
    }
}

fn int8_act() -> Act {
    Act::Int8 {
        quant: Int8Quant {
            block: Int8Block::B32,
            variant: Int8Variant::Plain,
            scale: ScaleType::F16,
            rounding: QRound::TiesEven,
        },
        fused: false,
    }
}

fn make_phase_score(near_tie: f64, n: usize, kl: f64, margin: f64, agree: bool) -> RunScore {
    let mut rs = RunScore::new(near_tie);
    for i in 0..n {
        rs.add(
            i,
            &RowScore {
                kl,
                topk_cos: 1.0,
                logit_dev: 0.0,
                margin,
                top1_agrees: agree,
                ref_top1_rank: usize::from(!agree),
            },
        );
    }
    rs
}

fn make_scored(near_p: f64, near_d: f64, kl: f64, agree: bool) -> Scored {
    Scored {
        first: make_phase_score(near_p, 2, kl, 1.0, agree),
        prefill: make_phase_score(near_p, 20, kl, 1.0, agree),
        decode: make_phase_score(near_d, 20, kl, 1.0, agree),
    }
}

#[test]
fn shadow_floors_cover_every_class_and_phase() {
    assert_eq!(
        SHADOW_FLOORS.len(),
        ShadowClass::ALL.len() * OffsetPhase::ALL.len()
    );
    for phase in OffsetPhase::ALL {
        let mut prev: Option<&ShadowFloor> = None;
        for class in ShadowClass::ALL {
            let fl = floor(class, phase);
            assert_eq!((fl.class, fl.phase), (class, phase));
            assert!(fl.kl_max > 0.0 && fl.kl_mean > 0.0);
            assert!(fl.kl_max >= fl.kl_mean);
            assert!(fl.near_tie > 0.0);
            assert!(fl.route_near_tie_share > 0.0);
            if let Some(p) = prev {
                assert!(
                    fl.kl_max >= p.kl_max
                        && fl.kl_mean >= p.kl_mean
                        && fl.near_tie >= p.near_tie
                        && fl.route_near_tie_share >= p.route_near_tie_share,
                    "shadow floor must be non-decreasing across ShadowClass::ALL: \
                         {p:?} vs {fl:?}"
                );
            }
            prev = Some(fl);
        }
    }
}

#[test]
fn shadow_class_follows_precision_report_not_config_name() {
    // Pure F32 prefill + F32 decode + F16 KV.
    let f32_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            kv_tag(Phase::Prefill, DType::F16),
            kv_tag(Phase::Decode, DType::F16),
        ],
        &[],
        &[],
    );
    assert_eq!(ShadowClass::for_phase(&f32_rep, First), F32);
    assert_eq!(ShadowClass::for_phase(&f32_rep, Prefill), F32);
    assert_eq!(ShadowClass::for_phase(&f32_rep, Decode), F32);

    // F16-operand prefill + F32 decode: decode inherits F16-operand upstream KV noise, while
    // neither phase is mixed.
    let coop_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            kv_tag(Phase::Prefill, DType::F16),
            kv_tag(Phase::Decode, DType::F16),
        ],
        &[],
        &[],
    );
    assert!(!coop_rep.prefill.mixed());
    assert!(!coop_rep.decode.mixed());
    assert_eq!(ShadowClass::for_phase(&coop_rep, Prefill), F16Operand);
    assert_eq!(ShadowClass::for_phase(&coop_rep, Decode), F16Operand);

    // Float compute on q8_0 KV cache -> Kv8.
    let kv8_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            kv_tag(Phase::Prefill, DType::Q8_0),
            kv_tag(Phase::Decode, DType::Q8_0),
        ],
        &[],
        &[],
    );
    assert_eq!(ShadowClass::for_phase(&kv8_rep, Prefill), Kv8);
    assert_eq!(ShadowClass::for_phase(&kv8_rep, Decode), Kv8);

    // Int8 prefill + F32 exempt router: Int8 and NOT mixed.
    let router_tag = DispatchTag {
        phase: Phase::Prefill,
        role: OpRole::Router,
        op: "MoeFfn",
        graph: 1,
        index: 1,
        part: Part::Router,
        prec: Some(Precision::Linear {
            act: Act::F32,
            weight: Weight::F32,
            acc: Acc::F32,
        }),
        rounds: None,
        kv: None,
        kernel: "native_gemv_f32_mrow8_v4",
        router_row: true,
        order: None,
    };
    let moe_int8 = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, int8_act(), "native_gemm_mmq_q4k_xp"),
            router_tag,
        ],
        &[],
        &[],
    );
    assert!(!moe_int8.prefill.mixed());
    assert_eq!(ShadowClass::for_phase(&moe_int8, Prefill), Int8);
}

#[test]
fn shadow_gate_passes_in_bound_and_fails_every_violation() {
    let f32_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let near = floor(F32, Prefill).near_tie;
    let zero_off = make_scored(near, near, 0.0, true);

    // 1. Clean in-bound pass (within F32 floor 5e-5 / 1e-5).
    let ok = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 5.0e-6, true),
        &zero_off,
        None,
        None,
    );
    assert!(ok.is_pass(), "{ok:?}");

    // 2. Dynamic bound: a sensitive model with emulated offset 2e-4 gets bound 2e-4 * 2.5 =
    //    5e-4, so a GPU distance of 3e-4 passes, while 6e-4 fails.
    let sensitive_off = make_scored(near, near, 2.0e-4, true);
    let ok_sens = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 3.0e-4, true),
        &sensitive_off,
        None,
        None,
    );
    assert!(ok_sens.is_pass(), "{ok_sens:?}");
    let fail_sens = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 6.0e-4, true),
        &sensitive_off,
        None,
        None,
    );
    assert!(fail_sens.is_fail());
    assert!(fail_sens.reasons().iter().any(|r| r.contains("kl_max")));
    assert!(fail_sens.reasons().iter().any(|r| r.contains("kl_mean")));

    // 3. kl_max over bound while kl_mean is under bound.
    let mut spike = make_scored(near, near, 1.0e-6, true);
    spike.prefill.add(
        99,
        &RowScore {
            kl: 9.0e-5,
            topk_cos: 1.0,
            logit_dev: 0.0,
            margin: 1.0,
            top1_agrees: true,
            ref_top1_rank: 0,
        },
    );
    let fail_max = evaluate_prompt(&f32_rep, &spike, &zero_off, None, None);
    assert!(fail_max.is_fail());
    assert!(fail_max.reasons().iter().any(|r| r.contains("kl_max")));
    assert!(!fail_max.reasons().iter().any(|r| r.contains("kl_mean")));

    // 4. Top-1 disagreement above near-tie fails.
    let fail_top1 = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 1.0e-6, false),
        &zero_off,
        None,
        None,
    );
    assert!(fail_top1.is_fail());
    assert!(fail_top1.reasons().iter().any(|r| r.contains("top-1")));

    // 5. Mixed Linear data types inside one phase are no failure of their own.
    let mixed_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Prefill, 1, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let ok_mixed = evaluate_prompt(
        &mixed_rep,
        &make_scored(near, near, 0.0, true),
        &zero_off,
        None,
        None,
    );
    assert!(ok_mixed.is_pass(), "{:?}", ok_mixed.reasons());

    // 6. MoE routing flip above uniform-share margin fails.
    let n_expert = 4usize;
    let near_route = floor(F32, Decode).route_near_tie_share / n_expert as f64;
    let r_ref = Routing {
        layers: vec![0],
        n_used: 1,
        n_expert,
        ids: vec![0; 20],
        scores: (0..20).flat_map(|_| [0.5f32, 0.2, 0.2, 0.1]).collect(),
    };
    let mut r_bad = r_ref.clone();
    r_bad.ids[5] = 1; // margin 0.3 > 0.10 / 4 = 0.025
    let mut rs = RouteScore::new(near_route);
    rs.add(&r_ref, &r_bad).unwrap();
    let fail_route = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 1.0e-6, true),
        &zero_off,
        Some(rs),
        None,
    );
    assert!(fail_route.is_fail());
    assert!(fail_route.reasons().iter().any(|r| r.contains("routing:")));
}

/// A prefill-only [`Scored`] whose row `i` has KL `kls[i]`, every top-1 in agreement.
fn prefill_rows(near: f64, kls: &[f64]) -> Scored {
    let mut prefill = RunScore::new(near);
    for (i, &kl) in kls.iter().enumerate() {
        prefill.add(
            i,
            &RowScore {
                kl,
                topk_cos: 1.0,
                logit_dev: 0.0,
                margin: 1.0,
                top1_agrees: true,
                ref_top1_rank: 0,
            },
        );
    }
    Scored {
        first: RunScore::new(near),
        prefill,
        decode: RunScore::new(near),
    }
}

/// The rows of a floor test's prefill phase: enough that one row over the bound still leaves
/// kl_mean, which the floor never changes, inside its bound.
const ROWS: usize = 64;

fn f32_prefill_report() -> PrecisionReport {
    PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    )
}

/// The prefill rows of a run with KL `at[i].1` at row `at[i].0` and zero elsewhere: a GPU run,
/// or one pair of emulated orders scored against each other.
fn gpu_rows(near: f64, at: &[(usize, f64)]) -> Scored {
    let mut kls = [0.0; ROWS];
    for &(row, kl) in at {
        kls[row] = kl;
    }
    prefill_rows(near, &kls)
}

/// The floor of `pairs`, the `i`th scored as `Forward` against the `i + 1`th order.
fn floor_of(pairs: &[Scored]) -> OrderFloor {
    OrderFloor::from_pairs(
        pairs
            .iter()
            .enumerate()
            .map(|(i, s)| ((SumOrder::Forward, SumOrder::ALL[i + 1]), s)),
    )
}

fn prefill_phase(v: &ShadowVerdict) -> ShadowPhaseResult {
    match v {
        ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => {
            phases[0].clone()
        }
        ShadowVerdict::NotEmulated(why) => panic!("{why}"),
    }
}

#[test]
fn the_floor_is_the_largest_pairwise_spread_per_row_and_sets_that_rows_limit_exactly() {
    let report = f32_prefill_report();
    let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
    let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
    let zero_off = prefill_rows(near, &[0.0; ROWS]);
    // Three order pairs: row 3's largest KL is 4 bounds (the middle pair's); row 7 moves a
    // thousandth of a bound in every pair.
    let pairs = [
        gpu_rows(near, &[(3, bound), (7, bound * 1.0e-3)]),
        gpu_rows(near, &[(3, bound * 4.0), (7, bound * 1.0e-4)]),
        gpu_rows(near, &[(3, bound * 2.0), (7, bound * 5.0e-4)]),
    ];
    let order_floor = floor_of(&pairs);
    let row_3 = order_floor.phase(OffsetPhase::Prefill)[&3];
    assert_eq!(row_3.kl, bound * 4.0);
    // The middle pair set it.
    assert_eq!(row_3.pair, (SumOrder::Forward, SumOrder::Pairwise));
    let verdict = |at: &[(usize, f64)]| {
        evaluate_prompt(
            &report,
            &gpu_rows(near, at),
            &zero_off,
            None,
            Some(&order_floor),
        )
    };

    // Over the bound, under the floor: the floor passes the row, and the phase says so.
    let saved = verdict(&[(3, bound * 3.0)]);
    assert!(saved.is_pass(), "{:?}", saved.reasons());
    let used = prefill_phase(&saved).floor;
    assert_eq!((used.lifted, used.saved, used.max_ratio), (1, 1, 4.0));
    // The same row with no floor is over the bound: the floor is what passed it.
    assert!(
        evaluate_prompt(
            &report,
            &gpu_rows(near, &[(3, bound * 3.0)]),
            &zero_off,
            None,
            None
        )
        .is_fail()
    );
    // Exactly at the floor passes; just over it fails.
    assert!(verdict(&[(3, bound * 4.0)]).is_pass());
    assert!(verdict(&[(3, bound * 4.0 * 1.001)]).is_fail());
    // The raise is that row's alone: row 5 has no floor, so over the bound it fails.
    assert!(verdict(&[(5, bound * 3.0)]).is_fail());
    // A planted error far past the spread fails with the floor present.
    assert!(verdict(&[(3, bound * 40.0)]).is_fail());
    assert!(verdict(&[(3, 1.0e-2)]).is_fail());
    // A row with a small spread is held to the bound, not to the spread: it passes under the
    // bound and fails over it.
    let held = verdict(&[(7, bound * 0.9)]);
    assert!(held.is_pass());
    assert_eq!(prefill_phase(&held).floor.saved, 0);
    assert!(verdict(&[(7, bound * 1.1)]).is_fail());
    // A non-finite GPU row fails whatever the floor.
    assert!(verdict(&[(3, f64::NAN)]).is_fail());
}

#[test]
fn only_the_float_and_int8_classes_take_the_floor_and_the_others_are_held_to_the_bound() {
    use Phase::{Decode, Prefill};
    let int8 = PrecisionReport::from_tags(
        &[
            linear_tag(Prefill, 0, int8_act(), "native_mmq"),
            linear_tag(Decode, 0, int8_act(), "native_mmv"),
        ],
        &[],
        &[],
    );
    let q8_kv = PrecisionReport::from_tags(
        &[
            linear_tag(Prefill, 0, Act::F32, "k"),
            kv_tag(Prefill, DType::Q8_0),
            linear_tag(Decode, 0, Act::F32, "k"),
        ],
        &[],
        &[],
    );
    // Int8 compute with a q8_0 KV cache written in the prefill: still the `Int8` class, whose
    // bounds are its own, but a quantized KV cache's codes flip, so it takes no floor.
    let int8_q8_kv = PrecisionReport::from_tags(
        &[
            linear_tag(Prefill, 0, int8_act(), "native_mmq"),
            kv_tag(Prefill, DType::Q8_0),
            linear_tag(Decode, 0, int8_act(), "native_mmv"),
        ],
        &[],
        &[],
    );
    for (name, report, class, applies) in [
        ("f32", f32_prefill_report(), ShadowClass::F32, true),
        ("int8", int8, ShadowClass::Int8, true),
        ("kv8", q8_kv, ShadowClass::Kv8, false),
        (
            "int8 on a q8 kv cache",
            int8_q8_kv,
            ShadowClass::Int8,
            false,
        ),
    ] {
        assert_eq!(
            ShadowClass::for_phase(&report, OffsetPhase::Prefill),
            class,
            "{name}"
        );
        assert_eq!(
            ShadowClass::phase_takes_order_floor(&report, OffsetPhase::Prefill),
            applies,
            "{name}"
        );
        assert_eq!(
            ShadowClass::report_takes_order_floor(&report),
            applies,
            "{name}"
        );
        let near = floor(class, OffsetPhase::Prefill).near_tie;
        let bound = floor(class, OffsetPhase::Prefill).kl_max;
        let zero_off = prefill_rows(near, &[0.0; ROWS]);
        // Row 3 moves four bounds between two emulated orders; the GPU is three bounds off.
        let order_floor = floor_of(&[gpu_rows(near, &[(3, bound * 4.0)])]);
        let gpu = gpu_rows(near, &[(3, bound * 3.0)]);
        let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
        let phase = prefill_phase(&v);
        assert_eq!(v.is_pass(), applies, "{name}: {:?}", v.reasons());
        assert_eq!(phase.floor.active, applies, "{name}");
        assert_eq!(phase.floor.lifted, usize::from(applies), "{name}");
        let line = v.format_lines("run");
        assert_eq!(line.contains("floor=n/a"), !applies, "{name}: {line}");
        if !applies {
            assert!(v.reasons().iter().any(|r| r.contains("kl_max")), "{name}");
        }
    }
}

/// Decode takes the class of the coarser of the prefill and decode math, and of a quantized KV
/// cache in either, so the floor follows the class of each phase, not of its own tags alone.
#[test]
fn a_mixed_report_gives_each_phase_the_floor_of_its_own_class() {
    use Phase::{Decode, Prefill};
    let linears = |prefill: Act, decode: Act| {
        PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, prefill, "k"),
                linear_tag(Decode, 0, decode, "k"),
            ],
            &[],
            &[],
        )
    };
    let q8_kv_prefill = PrecisionReport::from_tags(
        &[
            linear_tag(Prefill, 0, Act::F32, "k"),
            kv_tag(Prefill, DType::Q8_0),
            linear_tag(Decode, 0, Act::F32, "k"),
        ],
        &[],
        &[],
    );
    // A q8_0 KV cache written only in decode: the prefill phase never touched it, the decode
    // phase did, so the two phases differ in whether they take the floor.
    let q8_kv_decode = |act: Act| {
        PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, act, "k"),
                linear_tag(Decode, 0, act, "k"),
                kv_tag(Decode, DType::Q8_0),
            ],
            &[],
            &[],
        )
    };
    // (name, report, prefill class, decode class, prefill takes the floor, decode takes it)
    let cases = [
        (
            "float, q8 kv in decode only",
            q8_kv_decode(Act::F32),
            ShadowClass::F32,
            ShadowClass::Kv8,
            true,
            false,
        ),
        (
            "int8, q8 kv in decode only",
            q8_kv_decode(int8_act()),
            ShadowClass::Int8,
            ShadowClass::Int8,
            true,
            false,
        ),
        (
            "float prefill, int8 decode",
            linears(Act::F32, int8_act()),
            ShadowClass::F32,
            ShadowClass::Int8,
            true,
            true,
        ),
        (
            "int8 prefill, float decode",
            linears(int8_act(), Act::F32),
            ShadowClass::Int8,
            ShadowClass::Int8,
            true,
            true,
        ),
        (
            "q8 kv prefill, float decode",
            q8_kv_prefill,
            ShadowClass::Kv8,
            ShadowClass::Kv8,
            false,
            false,
        ),
    ];
    for (name, report, prefill_class, decode_class, prefill_floor, decode_floor) in cases {
        assert_eq!(
            ShadowClass::for_phase(&report, OffsetPhase::Prefill),
            prefill_class,
            "{name}"
        );
        assert_eq!(
            ShadowClass::for_phase(&report, OffsetPhase::Decode),
            decode_class,
            "{name}"
        );
        // Each phase: row 3 moves four of its own bounds between two emulated orders, and the
        // GPU is three bounds off, so only a floor can pass it.
        let phase_rows = |phase: OffsetPhase, class: ShadowClass, kl_of: &dyn Fn(f64) -> f64| {
            let f = floor(class, phase);
            (f.near_tie, gpu_rows(f.near_tie, &[(3, kl_of(f.kl_max))]))
        };
        let (near_p, gpu_p) = phase_rows(OffsetPhase::Prefill, prefill_class, &|b| b * 3.0);
        let (near_d, gpu_d) = phase_rows(OffsetPhase::Decode, decode_class, &|b| b * 3.0);
        let (_, spread_p) = phase_rows(OffsetPhase::Prefill, prefill_class, &|b| b * 4.0);
        let (_, spread_d) = phase_rows(OffsetPhase::Decode, decode_class, &|b| b * 4.0);
        let two = |p: &Scored, d: &Scored, near_p, near_d| Scored {
            first: RunScore::new(near_p),
            prefill: p.prefill.clone(),
            decode: RunScore {
                near_tie: near_d,
                ..d.prefill.clone()
            },
        };
        let gpu = two(&gpu_p, &gpu_d, near_p, near_d);
        let zero = two(
            &prefill_rows(near_p, &[0.0; ROWS]),
            &prefill_rows(near_d, &[0.0; ROWS]),
            near_p,
            near_d,
        );
        let order_floor = floor_of(&[two(&spread_p, &spread_d, near_p, near_d)]);
        let v = evaluate_prompt(&report, &gpu, &zero, None, Some(&order_floor));
        let phases = match &v {
            ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => phases,
            ShadowVerdict::NotEmulated(why) => panic!("{why}"),
        };
        for (phase, takes) in [
            (OffsetPhase::Prefill, prefill_floor),
            (OffsetPhase::Decode, decode_floor),
        ] {
            let p = phases
                .iter()
                .find(|p| p.phase == phase)
                .unwrap_or_else(|| panic!("{name}: no {phase:?} phase"));
            assert_eq!(p.floor.active, takes, "{name} {phase:?}");
            assert_eq!(
                p.checks[0].pass, takes,
                "{name} {phase:?}: the kl_max check"
            );
        }
        let line = v.format_lines("run");
        let n_a = line.matches("floor=n/a").count();
        let want = usize::from(!prefill_floor) + usize::from(!decode_floor);
        assert_eq!(n_a, want, "{name}: {line}");
    }
}

#[test]
fn a_non_finite_floor_lifts_nothing() {
    let report = f32_prefill_report();
    let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
    let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
    let zero_off = prefill_rows(near, &[0.0; ROWS]);
    let order_floor = floor_of(&[
        gpu_rows(near, &[(3, f64::INFINITY)]),
        gpu_rows(near, &[(3, f64::NAN)]),
    ]);
    let gpu = gpu_rows(near, &[(3, bound * 3.0)]);
    let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
    assert!(v.is_fail());
    let used = prefill_phase(&v).floor;
    assert_eq!((used.lifted, used.saved), (0, 0));
}

#[test]
fn the_phase_counts_what_the_floor_lifted_and_what_it_saved_and_logs_them() {
    let report = f32_prefill_report();
    let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
    let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
    let zero_off = prefill_rows(near, &[0.0; ROWS]);
    // Three rows lifted (floors 2, 3 and 6 bounds), one below the bound (never lifted).
    let order_floor = floor_of(&[gpu_rows(
        near,
        &[
            (2, bound * 2.0),
            (4, bound * 3.0),
            (9, bound * 6.0),
            (6, bound * 0.5),
        ],
    )]);
    // Row 2 passes only on its floor; row 4 is lifted and passes on the bound anyway; row 6
    // is under the bound. Row 9 is lifted and unmeasured by the GPU (zero).
    let gpu = gpu_rows(
        near,
        &[(2, bound * 1.5), (4, bound * 0.5), (6, bound * 0.9)],
    );
    let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
    assert!(v.is_pass(), "{:?}", v.reasons());
    let used = prefill_phase(&v).floor;
    assert_eq!(used.rows, ROWS);
    assert_eq!(used.lifted, 3);
    assert_eq!(used.saved, 1);
    assert_eq!(used.max_ratio, 6.0);
    // Row 2 is the worst GPU row, with a floor of 2 bounds.
    assert_eq!(used.at_worst, bound * 2.0);
    let line = v.format_lines("run");
    assert!(line.contains("lifted=3/64 saved=1"), "{line}");
    assert!(line.contains("max_floor/bound=6.00"), "{line}");
    // The worst lifted row is row 9, and the log names the pair that set its floor.
    assert_eq!(used.worst_lifted.map(|(pos, _)| pos), Some(9));
    assert!(line.contains("worst_lifted=pos 9"), "{line}");
    assert!(line.contains("set_by=Forward/Reversed"), "{line}");
}

#[test]
fn two_failing_rows_report_the_largest_failing_kl_not_the_largest_ratio() {
    let report = f32_prefill_report();
    let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
    let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
    let zero_off = prefill_rows(near, &[0.0; ROWS]);
    // Row 5 has no floor and fails at 3 bounds (ratio 3); row 8 has a floor of 5 bounds and
    // fails at 6 (ratio 1.2) with the larger KL.
    let order_floor = floor_of(&[gpu_rows(near, &[(8, bound * 5.0)])]);
    let gpu = gpu_rows(near, &[(5, bound * 3.0), (8, bound * 6.0)]);
    let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
    let ShadowVerdict::Fail {
        structured_failures,
        ..
    } = &v
    else {
        panic!("{v:?}");
    };
    let measured: Vec<f64> = structured_failures
        .iter()
        .filter_map(|f| match f {
            ShadowFailure::Numeric {
                metric: "kl_max",
                measured,
                ..
            } => Some(*measured),
            _ => None,
        })
        .collect();
    assert_eq!(measured, vec![bound * 6.0]);
}

#[test]
fn shadow_run_outcome_enforces_min_top1_scored_and_not_emulated() {
    let f32_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let near = floor(F32, Prefill).near_tie;
    let zero_off = make_scored(near, near, 0.0, true);

    // Vacuous top1_scored (< MIN_TOP1_SCORED = 16) fails at run finalization.
    let vacuous_scores = Scored {
        first: make_phase_score(near, 2, 0.0, 1.0, true),
        prefill: make_phase_score(near, 5, 0.0, 1.0, true),
        decode: make_phase_score(near, 5, 0.0, 1.0, true),
    };
    let v = evaluate_prompt(&f32_rep, &vacuous_scores, &zero_off, None, None);
    assert!(v.is_pass());
    let run = ShadowRunOutcome::finalize("gpu-float", vec![(0, v)], true);
    assert_eq!(run.status, ShadowRunStatus::Fail);
    assert!(
        run.vacuity_failures
            .iter()
            .any(|f| f.contains("shadow prefill")),
        "{:?}",
        run.vacuity_failures
    );
    assert!(
        run.vacuity_failures
            .iter()
            .any(|f| f.contains("shadow decode")),
        "{:?}",
        run.vacuity_failures
    );

    // All prompts NotEmulated -> ShadowRunStatus::NotEmulated with zero failures.
    let ne = ShadowRunOutcome::finalize(
        "gpu-float",
        vec![(0, ShadowVerdict::NotEmulated("no precision".into()))],
        true,
    );
    assert_eq!(ne.status, ShadowRunStatus::NotEmulated);
    assert_eq!(ne.emulated_prompts, 0);
    assert!(ne.failures.is_empty());

    // `batched_prefill = false` exempts prefill from MIN_TOP1_SCORED while still enforcing
    // decode anti-vacuity.
    let no_prefill_scores = Scored {
        first: RunScore::new(near),
        prefill: RunScore::new(near),
        decode: make_phase_score(near, MIN_TOP1_SCORED, 1.0e-6, 1.0, true),
    };
    let v_no_pf = evaluate_prompt(&f32_rep, &no_prefill_scores, &zero_off, None, None);
    assert!(v_no_pf.is_pass());
    let run_no_pf = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_no_pf)], false);
    assert_eq!(run_no_pf.status, ShadowRunStatus::Pass, "{run_no_pf:?}");
    assert!(run_no_pf.vacuity_failures.is_empty());

    // MoE routing vacuity (`rt.scored < MIN_TOP1_SCORED`) fails finalization even when logits
    // clear MIN_TOP1_SCORED and there are zero routing flips.
    let n_expert = 4usize;
    let near_route = floor(F32, Decode).route_near_tie_share / n_expert as f64;
    let r_small = Routing {
        layers: vec![0],
        n_used: 1,
        n_expert,
        ids: vec![0; 4],
        scores: (0..4).flat_map(|_| [0.5f32, 0.2, 0.2, 0.1]).collect(),
    };
    let mut rs_small = RouteScore::new(near_route);
    rs_small.add(&r_small, &r_small).unwrap();
    let v_route_vac = evaluate_prompt(
        &f32_rep,
        &make_scored(near, near, 1.0e-6, true),
        &zero_off,
        Some(rs_small),
        None,
    );
    assert!(v_route_vac.is_pass());
    let run_route_vac = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_route_vac)], true);
    assert_eq!(run_route_vac.status, ShadowRunStatus::Fail);
    assert!(
        run_route_vac
            .vacuity_failures
            .iter()
            .any(|f| f.contains("shadow routing")),
        "{:?}",
        run_route_vac.vacuity_failures
    );
}

#[test]
fn shadow_gate_rejects_non_finite_or_negative_offset_and_non_finite_gpu_kl() {
    let f32_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let near = floor(F32, Prefill).near_tie;
    let clean_gpu = make_scored(near, near, 1.0e-6, true);
    let zero_off = make_scored(near, near, 0.0, true);
    let fl_max = floor(F32, Prefill).kl_max;
    let fl_mean = floor(F32, Prefill).kl_mean;

    // +inf, NaN, and negative offsets must clamp bounds to finite class floors AND fail the
    // phase explicitly.
    for bad_offset in [f64::INFINITY, f64::NAN, -1.0e-3] {
        let off_phase = make_phase_score(near, 20, bad_offset, 1.0, true);
        let b = ShadowBound::from_offset(F32, Prefill, Some(&off_phase));
        assert!(
            b.kl_max.is_finite() && b.kl_max == fl_max,
            "bad offset {bad_offset:?} produced bound kl_max {}",
            b.kl_max
        );
        assert!(
            b.kl_mean.is_finite() && b.kl_mean == fl_mean,
            "bad offset {bad_offset:?} produced bound kl_mean {}",
            b.kl_mean
        );
        let bad_off = make_scored(near, near, bad_offset, true);
        let verdict = evaluate_prompt(&f32_rep, &clean_gpu, &bad_off, None, None);
        assert!(
            verdict.is_fail(),
            "bad offset {bad_offset:?} must fail shadow gate: {verdict:?}"
        );
        assert!(
            verdict
                .reasons()
                .iter()
                .any(|r| r.contains("invalid emulated offset")),
            "{:?}",
            verdict.reasons()
        );
    }

    // NaN and +inf GPU KL must fail both kl_max and kl_mean checks (never silently pass via
    // `Check::at_most`'s NaN-lenient comparison).
    for bad_gpu_kl in [f64::NAN, f64::INFINITY] {
        let mut bad_gpu = make_scored(near, near, 1.0e-6, true);
        bad_gpu.prefill.add(
            99,
            &RowScore {
                kl: bad_gpu_kl,
                topk_cos: 1.0,
                logit_dev: 0.0,
                margin: 1.0,
                top1_agrees: true,
                ref_top1_rank: 0,
            },
        );
        let verdict = evaluate_prompt(&f32_rep, &bad_gpu, &zero_off, None, None);
        assert!(
            verdict.is_fail(),
            "non-finite GPU KL {bad_gpu_kl:?} must fail shadow gate: {verdict:?}"
        );
        assert!(
            verdict.reasons().iter().any(|r| r.contains("kl_max"))
                || verdict.reasons().iter().any(|r| r.contains("kl_mean")),
            "{:?}",
            verdict.reasons()
        );
        // When kl_mean is NaN/+inf it must fail kl_mean; when kl_max is NaN/+inf it must fail
        // kl_max as well.
        let prefill_res = verdict
            .phases()
            .iter()
            .find(|p| p.phase == Prefill)
            .expect("prefill phase");
        assert!(
            !prefill_res.checks[1].pass,
            "kl_mean check must fail for {bad_gpu_kl:?}"
        );
        if bad_gpu_kl.is_infinite() {
            assert!(
                !prefill_res.checks[0].pass,
                "kl_max check must fail for +inf"
            );
        }
    }
    // Directly test NaN in `kl.worst.value` (which `RunScore::add` doesn't overwrite if finite
    // rows were added first): a phase whose `kl_max` itself is NaN must also fail `kl_max`.
    let mut nan_max_gpu = make_scored(near, near, 1.0e-6, true);
    nan_max_gpu.prefill.kl.worst.value = f64::NAN;
    let v_nan_max = evaluate_prompt(&f32_rep, &nan_max_gpu, &zero_off, None, None);
    assert!(v_nan_max.is_fail());
    let prefill_res = v_nan_max
        .phases()
        .iter()
        .find(|p| p.phase == Prefill)
        .expect("prefill phase");
    assert!(!prefill_res.checks[0].pass, "NaN kl_max must fail");
    assert!(v_nan_max.reasons().iter().any(|r| r.contains("kl_max")));
}

#[test]
fn unmatched_not_emulated_prompt_sets_shadow_run_status_to_fail() {
    let f32_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let near = floor(F32, Prefill).near_tie;
    let zero_off = make_scored(near, near, 0.0, true);
    let pass_gpu = make_scored(near, near, 1.0e-6, true);
    let pass = evaluate_prompt(&f32_rep, &pass_gpu, &zero_off, None, None);
    assert!(pass.is_pass());

    // 1. Unmatched NotEmulated alongside a passing prompt -> Fail.
    let with_pass = ShadowRunOutcome::finalize_for(
        "synthetic-f32",
        "gpu",
        Some(&RunEnv::coopmat()),
        vec![
            (0, pass),
            (
                1,
                ShadowVerdict::NotEmulated("unexpected refusal reason".into()),
            ),
        ],
        true,
        true,
    );
    assert_eq!(with_pass.status, ShadowRunStatus::Fail);
    assert_eq!(with_pass.known_defects.unexpected_not_emulated.len(), 1);
    assert_eq!(with_pass.known_defects.unexpected_failures.len(), 1);

    // 2. Unmatched NotEmulated alongside a matched-known NotEmulated prompt -> Fail.
    let with_known = ShadowRunOutcome::finalize_for(
        "synthetic-f16",
        "gpu-ub32",
        Some(&RunEnv::coopmat()),
        vec![
            (
                1,
                ShadowVerdict::NotEmulated("the report is refused: 13 conflicted ops".into()),
            ),
            (
                2,
                ShadowVerdict::NotEmulated("unexpected refusal reason".into()),
            ),
        ],
        true,
        true,
    );
    assert_eq!(with_known.status, ShadowRunStatus::Fail);
    assert_eq!(with_known.known_defects.matched_known.len(), 1);
    assert_eq!(with_known.known_defects.unexpected_not_emulated.len(), 1);
    assert!(with_known.known_defects.stale_defects.is_empty());
}

/// One Linear per activation of `prefill` and of `decode`, plus `extra`.
fn linears_report(prefill: &[Act], decode: &[Act], extra: &[DispatchTag]) -> PrecisionReport {
    let kernel = |act: Act| match act {
        Act::F32 => "f32_k",
        Act::F16 => "f16_k",
        Act::Int8 { .. } => "int8_k",
        _ => "other_k",
    };
    let tags: Vec<DispatchTag> = [(Phase::Prefill, prefill), (Phase::Decode, decode)]
        .into_iter()
        .flat_map(|(phase, acts)| {
            (0u32..)
                .zip(acts)
                .map(move |(i, &act)| linear_tag(phase, i, act, kernel(act)))
        })
        .chain(extra.iter().cloned())
        .collect();
    PrecisionReport::from_tags(&tags, &[], &[])
}

/// Every [`MathClass`], finest first.
const MATH_CLASSES: [MathClass; 5] = [
    MathClass::F32,
    MathClass::F16Operand,
    MathClass::Bf16Operand,
    MathClass::Int8,
    MathClass::Fp8,
];

#[test]
fn the_class_of_a_compute_type_never_gets_finer_as_the_type_gets_coarser() {
    // With `shadow_floors_cover_every_class_and_phase`, this is what makes the finest type of a
    // mix the one with the strictest fixed limits.
    for kv_quant in [false, true] {
        for pair in MATH_CLASSES.windows(2) {
            assert!(
                ShadowClass::from_math_and_kv(pair[0], kv_quant)
                    <= ShadowClass::from_math_and_kv(pair[1], kv_quant),
                "{pair:?} kv_quant={kv_quant}"
            );
        }
    }
}

/// The premise of [`ShadowClass::phase_takes_order_floor`] asking nothing of a mix's own types.
#[test]
fn every_class_finer_than_one_that_takes_the_order_floor_takes_it_too() {
    for kv_quant in [false, true] {
        let takes: Vec<bool> = MATH_CLASSES
            .iter()
            .map(|&m| ShadowClass::from_math_and_kv(m, kv_quant).takes_order_floor(kv_quant))
            .collect();
        assert!(
            takes.windows(2).all(|pair| pair[0] || !pair[1]),
            "kv_quant={kv_quant}: {takes:?}"
        );
    }
}

#[test]
fn a_mixed_phase_takes_the_strictest_types_class_whatever_its_share_of_the_linears() {
    let int8 = int8_act();
    for (name, acts) in [
        ("strict majority", [Act::F32, Act::F32, Act::F32, int8]),
        ("one strict tail kernel", [int8, int8, int8, Act::F32]),
    ] {
        let report = linears_report(&acts, &[], &[]);
        assert!(report.prefill.mixed(), "{name}");
        for phase in [First, Prefill] {
            assert_eq!(ShadowClass::for_phase(&report, phase), F32, "{name}");
            assert_eq!(
                ShadowClass::near_tie_for_phase(&report, phase),
                floor(F32, phase).near_tie,
                "{name}"
            );
        }
    }
}

/// LFM3 Q4 `gpu` prompt 0 prefill on RDNA4 RADV (`docs/testing/gpu-tolerance.md`): a mix of
/// F16-operand and int8 Linears, far past the F16-operand floors and inside the limits computed
/// from the offset of its own emulation.
#[test]
fn a_mixed_phase_past_the_strict_floor_is_held_to_the_limit_of_its_own_offset() {
    let report = linears_report(&[Act::F16, int8_act()], &[], &[]);
    let near = ShadowClass::near_tie_for_phase(&report, Prefill);
    // A phase of `ROWS` rows with this worst KL and this mean KL.
    let rows = |max: f64, mean: f64| {
        let mut kls = [(mean * ROWS as f64 - max) / (ROWS - 1) as f64; ROWS];
        kls[0] = max;
        prefill_rows(near, &kls)
    };
    // The offset behind the card's limits, 1.224e-2 and 5.793e-3.
    let offset = rows(1.224e-2 / SHADOW_KL_MULTIPLE, 5.793e-3 / SHADOW_KL_MULTIPLE);
    let judge = |max, mean| evaluate_prompt(&report, &rows(max, mean), &offset, None, None);
    let fl = floor(F16Operand, Prefill);
    assert!(3.586e-3 > fl.kl_max && 1.790e-3 > fl.kl_mean);
    let v = judge(3.586e-3, 1.790e-3);
    assert!(v.is_pass(), "{:?}", v.reasons());
    for (metric, max, mean) in [("kl_max", 1.3e-2, 1.790e-3), ("kl_mean", 1.2e-2, 6.0e-3)] {
        let v = judge(max, mean);
        assert_eq!(v.reasons().len(), 1, "{metric}: {:?}", v.reasons());
        assert!(v.reasons()[0].contains(metric), "{:?}", v.reasons());
    }
}

#[test]
fn a_mixed_phase_over_the_strict_bound_fails_each_metric_the_loose_class_would_pass() {
    let mixed = linears_report(&[Act::F32, int8_act()], &[], &[]);
    let loose = linears_report(&[int8_act()], &[], &[]);
    let strict = floor(F32, OffsetPhase::Prefill);
    let between = (strict.near_tie + floor(Int8, OffsetPhase::Prefill).near_tie) / 2.0;
    // The GPU's prefill KLs, and whether one more row misses the top-1 at a margin between the
    // two classes' near ties.
    let judge = |report: &PrecisionReport, kls: &[f64], miss: bool| {
        let near = ShadowClass::near_tie_for_phase(report, OffsetPhase::Prefill);
        let mut gpu = prefill_rows(near, kls);
        if miss {
            gpu.prefill.add(
                kls.len(),
                &RowScore {
                    kl: 0.0,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    margin: between,
                    top1_agrees: false,
                    ref_top1_rank: 1,
                },
            );
        }
        evaluate_prompt(report, &gpu, &prefill_rows(near, &[0.0; ROWS]), None, None)
    };
    let mut spike = [0.0; ROWS];
    spike[3] = strict.kl_max * 2.0;
    let mean = [strict.kl_mean * 2.0; ROWS];
    let zero = [0.0; ROWS];
    for (metric, kls, miss) in [
        ("kl_max", spike, false),
        ("kl_mean", mean, false),
        ("top-1", zero, true),
    ] {
        let v = judge(&mixed, &kls, miss);
        assert!(v.is_fail(), "{metric}: {v:?}");
        assert_eq!(v.reasons().len(), 1, "{metric}: {:?}", v.reasons());
        assert!(v.reasons()[0].contains(metric), "{:?}", v.reasons());
        let unmixed = judge(&loose, &kls, miss);
        assert!(unmixed.is_pass(), "{metric}: {:?}", unmixed.reasons());
    }
}

#[test]
fn a_mix_inside_the_strict_bound_passes_and_is_printed_once_and_not_as_a_failure() {
    let report = linears_report(&[Act::F32, int8_act()], &[Act::F32], &[]);
    let near = |phase| ShadowClass::near_tie_for_phase(&report, phase);
    let scored = make_scored(near(Prefill), near(Decode), 0.0, true);
    let v = evaluate_prompt(&report, &scored, &scored, None, None);
    assert!(v.is_pass(), "{:?}", v.reasons());
    let [first, prefill, decode] = v.phases() else {
        panic!("{v:?}");
    };
    assert!(first.mixed && prefill.mixed && !decode.mixed);
    assert!(first.mix.is_some() && prefill.mix.is_none() && decode.mix.is_none());
    let lines = v.format_lines("run");
    assert_eq!(
        lines.matches("mixed Linear data types").count(),
        1,
        "{lines}"
    );
    assert!(
        lines.contains(
            "(F32 Int8/b32; kernels: f32_k=F32, int8_k=Int8/b32), held to the F32 fixed limits"
        ),
        "{lines}"
    );
    assert!(!lines.contains("FAIL"), "{lines}");
}

#[test]
fn a_mix_on_a_quantized_kv_cache_is_judged_as_kv8_and_takes_no_order_floor() {
    for finer in [Act::F32, Act::F16] {
        let report = linears_report(
            &[finer, int8_act()],
            &[finer, int8_act()],
            &[kv_tag(Phase::Prefill, DType::Q8_0)],
        );
        for phase in OffsetPhase::ALL {
            assert_eq!(ShadowClass::for_phase(&report, phase), Kv8, "{phase:?}");
            assert!(!ShadowClass::phase_takes_order_floor(&report, phase));
        }
    }
}

#[test]
fn a_mixed_phase_takes_its_own_types_and_an_unmixed_decode_inherits_as_before() {
    let int8 = int8_act();
    for (name, prefill, decode, prefill_class, decode_class) in [
        (
            "mixed decode after a finer unmixed prefill",
            vec![Act::F16],
            vec![Act::F32, int8],
            F16Operand,
            F32,
        ),
        (
            "mixed decode after a coarser unmixed prefill",
            vec![int8],
            vec![Act::F32, Act::F16],
            Int8,
            F32,
        ),
        (
            "unmixed f32 decode after a mixed prefill",
            vec![Act::F32, int8],
            vec![Act::F32],
            F32,
            Int8,
        ),
        (
            "unmixed f16 decode after a mixed prefill",
            vec![Act::F32, int8],
            vec![Act::F16],
            F32,
            Int8,
        ),
    ] {
        let report = linears_report(&prefill, &decode, &[]);
        assert_eq!(
            (
                ShadowClass::for_phase(&report, Prefill),
                ShadowClass::for_phase(&report, Decode)
            ),
            (prefill_class, decode_class),
            "{name}"
        );
    }
}

#[test]
fn a_mixed_phase_takes_the_order_floor_only_when_every_type_of_it_does() {
    for (other, takes) in [(int8_act(), true), (Act::Fp8, false)] {
        let report = linears_report(&[Act::F32, other], &[], &[]);
        assert_eq!(ShadowClass::for_phase(&report, Prefill), F32);
        assert_eq!(
            ShadowClass::phase_takes_order_floor(&report, Prefill),
            takes,
            "{other:?}"
        );
    }
}

/// A mixed decode's own types both take the floor, but the decode it would be unmixed inherits
/// the prefill's `FP8`, which takes none.
#[test]
fn a_mixed_decode_takes_no_order_floor_after_an_fp8_prefill() {
    for (prefill, takes) in [(Act::F32, true), (Act::Fp8, false)] {
        let report = linears_report(&[prefill], &[Act::F32, Act::F16], &[]);
        assert_eq!(ShadowClass::for_phase(&report, Decode), F32);
        assert_eq!(
            ShadowClass::phase_takes_order_floor(&report, Decode),
            takes,
            "{prefill:?}"
        );
    }
}

/// What a phase is judged by.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Judged {
    class: ShadowClass,
    kl_max: f64,
    kl_mean: f64,
    near_tie: f64,
    route_near_tie_share: f64,
    order_floor: bool,
}

/// The rule from before a mix was allowed, frozen here with its own floors and no call into the
/// code under test: the coarsest class the phase ran (attention included), the decode inheriting
/// the prefill's class and quantized KV cache. The routing share was one for the whole run, the
/// decode's, so it is that of `OffsetPhase::Decode` here whatever `phase` is asked about.
fn coarsest_class_rule(
    report: &PrecisionReport,
    phase: OffsetPhase,
    offset: Option<&RunScore>,
) -> Judged {
    let coarsest = |p: &PhaseMath| p.linear.iter().chain(&p.attention).map(|m| m.class()).max();
    let quantized = |p: &PhaseMath| p.kv.contains(&DType::Q8_0);
    let (compute, kv_quant) = match phase {
        First | Prefill => (coarsest(&report.prefill), quantized(&report.prefill)),
        Decode => (
            coarsest(&report.prefill).max(coarsest(&report.decode)),
            quantized(&report.prefill) || quantized(&report.decode),
        ),
    };
    let class = match compute.unwrap_or(MathClass::F32) {
        MathClass::Fp8 => Fp8,
        MathClass::Int8 => Int8,
        _ if kv_quant => Kv8,
        MathClass::Bf16Operand => Bf16Operand,
        MathClass::F16Operand => F16Operand,
        MathClass::F32 => F32,
    };
    let (kl_max, kl_mean, near_tie, route_near_tie_share) = match (class, phase) {
        (F32, _) => (5.0e-5, 1.0e-5, 0.25, 0.10),
        (F16Operand, _) => (1.0e-4, 2.0e-5, 0.25, 0.25),
        (Bf16Operand, _) => (1.0e-3, 2.0e-4, 1.00, 0.50),
        (Kv8, First) => (1.0e-3, 5.0e-4, 1.00, 0.50),
        (Kv8, _) => (5.0e-3, 1.0e-3, 1.00, 0.50),
        (Int8 | Fp8, First) => (1.0e-2, 5.0e-3, 1.50, 0.50),
        (Int8 | Fp8, _) => (1.0e-2, 2.0e-3, 1.50, 0.50),
    };
    let route_near_tie_share = match phase {
        Decode => route_near_tie_share,
        First | Prefill => coarsest_class_rule(report, Decode, None).route_near_tie_share,
    };
    let scaled = |v: Option<f64>, floor: f64| v.map_or(floor, |v| (v * 2.5).max(floor));
    Judged {
        class,
        kl_max: scaled(offset.map(|o| o.kl.worst.value), kl_max),
        kl_mean: scaled(offset.map(|o| o.kl.mean()), kl_mean),
        near_tie,
        route_near_tie_share,
        order_floor: match class {
            F32 | F16Operand | Bf16Operand => true,
            Int8 => !kv_quant,
            Kv8 | Fp8 => false,
        },
    }
}

/// Every set of Linear types in the prefill and in the decode (the empty one included, and two
/// int8 quantizers, which are one class), with the KV cache quantized or not and no, f32 or f16
/// attention in each.
#[test]
fn an_unmixed_phase_resolves_as_before_and_a_mixed_one_is_never_looser() {
    let types = [
        Math::F32,
        Math::F16Operand,
        Math::Bf16Operand,
        Math::Int8(Int8Act::Block32),
        Math::Int8(Int8Act::Block32TwoCode),
        Math::Fp8,
    ];
    let mut halves = Vec::new();
    for set in 0..1u32 << types.len() {
        let linear: Vec<Math> = (0..types.len())
            .filter(|i| set & (1 << i) != 0)
            .map(|i| types[i])
            .collect();
        for attention in [None, Some(Math::F32), Some(Math::F16Operand)] {
            for kv in [DType::F16, DType::Q8_0] {
                halves.push(PhaseMath {
                    linear: linear.clone(),
                    attention: attention.into_iter().collect(),
                    kv: vec![kv],
                    ..Default::default()
                });
            }
        }
    }
    let offset = make_phase_score(0.25, 20, 1.0e-3, 1.0, true);
    let (mut unmixed, mut mixed, mut tighter) = (0, 0, 0);
    for prefill in &halves {
        for decode in &halves {
            let report = PrecisionReport {
                prefill: prefill.clone(),
                decode: decode.clone(),
                ..Default::default()
            };
            for phase in OffsetPhase::ALL {
                for off in [None, Some(&offset)] {
                    let old = coarsest_class_rule(&report, phase, off);
                    let bound = ShadowBound::from_offset(
                        ShadowClass::for_phase(&report, phase),
                        phase,
                        off,
                    );
                    let (prefill_share, decode_share) = ShadowClass::route_near_tie_shares(&report);
                    let new = Judged {
                        class: bound.class,
                        kl_max: bound.kl_max,
                        kl_mean: bound.kl_mean,
                        near_tie: ShadowClass::near_tie_for_phase(&report, phase),
                        route_near_tie_share: match phase {
                            First | Prefill => prefill_share,
                            Decode => decode_share,
                        },
                        order_floor: ShadowClass::phase_takes_order_floor(&report, phase),
                    };
                    let mixes = match phase {
                        First | Prefill => prefill.mixed(),
                        Decode => decode.mixed(),
                    };
                    if !mixes {
                        unmixed += 1;
                        assert_eq!(new, old, "{phase:?}: {report:?}");
                        continue;
                    }
                    mixed += 1;
                    // The class of the finest type present (`types` is finest first), on the
                    // phase's KV cache, the prefill's included for a decode.
                    let (own, kv_quant) = match phase {
                        First | Prefill => (prefill, prefill.kv.contains(&DType::Q8_0)),
                        Decode => (
                            decode,
                            prefill.kv.contains(&DType::Q8_0) || decode.kv.contains(&DType::Q8_0),
                        ),
                    };
                    let finest = types.iter().find(|t| own.linear.contains(t)).unwrap();
                    let expected = match finest {
                        Math::Fp8 => Fp8,
                        Math::Int8(_) => Int8,
                        _ if kv_quant => Kv8,
                        Math::Bf16Operand => Bf16Operand,
                        Math::F16Operand => F16Operand,
                        Math::F32 => F32,
                    };
                    assert_eq!(new.class, expected, "{phase:?}: {report:?}");
                    tighter += usize::from(new != old);
                    assert!(
                        new.kl_max <= old.kl_max
                            && new.kl_mean <= old.kl_mean
                            && new.near_tie <= old.near_tie
                            && new.route_near_tie_share <= old.route_near_tie_share
                            && (old.order_floor || !new.order_floor),
                        "{phase:?}: {new:?} is looser than {old:?}: {report:?}"
                    );
                }
            }
        }
    }
    assert!(
        unmixed > 0 && mixed > 0 && tighter > 0,
        "{unmixed} {mixed} {tighter}"
    );
}

/// Without F32 among a mix's types the finest one present is not F32: routers, F32-stored weights
/// and f32 attention are not types of the mix.
#[test]
fn a_mix_takes_the_finest_type_of_its_own_linears_not_of_what_runs_beside_them() {
    let half = PhaseMath {
        linear: vec![Math::F16Operand, Math::Int8(Int8Act::Block32)],
        attention: vec![Math::F32],
        router: vec![Math::F32],
        f32_weight: vec!["native_q4k"],
        ..Default::default()
    };
    let report = PrecisionReport {
        prefill: half.clone(),
        decode: half,
        ..Default::default()
    };
    for phase in OffsetPhase::ALL {
        assert_eq!(
            ShadowClass::for_phase(&report, phase),
            F16Operand,
            "{phase:?}"
        );
    }
}

#[test]
fn a_mixed_decode_is_printed_once_and_is_no_failure() {
    let report = linears_report(&[Act::F32], &[Act::F32, int8_act()], &[]);
    let near = floor(F32, Prefill).near_tie;
    let clean = make_scored(near, near, 0.0, true);
    let verdict = evaluate_prompt(&report, &clean, &clean, None, None);
    assert!(verdict.is_pass(), "{:?}", verdict.reasons());
    let log = verdict.format_lines("gpu prompt 0");
    assert_eq!(
        log.matches("decode [F32]: mixed Linear data types").count(),
        1,
        "{log}"
    );
    assert!(
        !log.contains("prefill [F32]: mixed") && !log.contains("FAIL"),
        "{log}"
    );
}

/// The verdict on a run that fed 20 positions, its logit rows at `positions` of which the first
/// `prefill_rows` are the prefill's, whose router picks another expert at `pos` alone, by a margin
/// of 0.08: over the F32 and F16-operand shares of 4 experts (0.025, 0.0625) and under the Int8 one
/// (0.125).
fn routing_verdict(
    report: &PrecisionReport,
    pos: usize,
    positions: std::ops::Range<usize>,
    prefill_rows: usize,
) -> ShadowVerdict {
    let n_expert = 4usize;
    let reference = Routing {
        layers: vec![0],
        n_used: 1,
        n_expert,
        ids: vec![0; 20],
        scores: (0..20).flat_map(|_| [0.5f32, 0.42, 0.1, 0.1]).collect(),
    };
    let mut test = reference.clone();
    test.ids[pos] = 1;
    let positions: Vec<usize> = positions.collect();
    let mut routing = route_score(report, n_expert, &positions, prefill_rows);
    routing.add(&reference, &test).unwrap();
    let scored = Scored {
        first: RunScore::new(ShadowClass::near_tie_for_phase(report, First)),
        prefill: RunScore::new(ShadowClass::near_tie_for_phase(report, Prefill)),
        decode: RunScore::new(ShadowClass::near_tie_for_phase(report, Decode)),
    };
    evaluate_prompt(report, &scored, &scored, Some(routing), None)
}

#[test]
fn a_routing_flip_is_held_to_the_share_of_the_phase_of_its_position() {
    let int8 = int8_act();
    let (mix, pure_int8, pure_f32): (&[Act], &[Act], &[Act]) =
        (&[Act::F32, int8], &[int8], &[Act::F32]);
    // (name, prefill, decode, fails at the last prefill position, fails at the first decode one)
    for (name, prefill, decode, at_prefill, at_decode) in [
        (
            "mixed prefill, inheriting decode",
            mix,
            pure_int8,
            true,
            false,
        ),
        (
            "unmixed int8 prefill, mixed decode",
            pure_int8,
            mix,
            false,
            true,
        ),
        (
            "unmixed f32 prefill, mixed decode",
            pure_f32,
            mix,
            false,
            true,
        ),
        (
            "mixed prefill, unmixed f32 decode",
            mix,
            pure_f32,
            true,
            false,
        ),
        ("int8 throughout", pure_int8, pure_int8, false, false),
        ("f32 throughout", pure_f32, pure_f32, true, true),
    ] {
        let report = linears_report(prefill, decode, &[]);
        for (pos, fails) in [(9, at_prefill), (10, at_decode)] {
            let verdict = routing_verdict(&report, pos, 0..20, 10);
            assert_eq!(
                verdict.is_fail(),
                fails,
                "{name}, position {pos}: {:?}",
                verdict.reasons()
            );
            if fails {
                assert!(verdict.reasons()[0].starts_with("routing: "), "{name}");
            }
        }
    }
    // With no prefill row the whole prompt went through per-token forwards, the decode's.
    let report = linears_report(pure_int8, mix, &[]);
    assert!(routing_verdict(&report, 0, 0..20, 0).is_fail());
}

#[test]
fn a_routing_line_names_both_margins_only_when_they_differ() {
    let int8 = int8_act();
    let split = linears_report(&[Act::F32, int8], &[int8], &[]);
    let log = routing_verdict(&split, 9, 0..20, 10).format_lines("gpu prompt 0");
    assert!(
        log.contains("near=2.5000e-2 before position 10, 1.2500e-1 from it"),
        "{log}"
    );
    let one = linears_report(&[int8], &[int8], &[]);
    let log = routing_verdict(&one, 9, 0..20, 10).format_lines("gpu prompt 0");
    assert!(log.contains("near=1.2500e-1, widest="), "{log}");

    // The failure of a counted flip names the margins the same way.
    let failure = "routing: the router selects other experts at position/layer (reference margin) \
                   9/0 (8.000e-2), each over";
    assert_eq!(
        routing_verdict(&split, 9, 0..20, 10).reasons(),
        [format!(
            "{failure} its position's near tie (2.5000e-2 before position 10, 1.2500e-1 from it)"
        )]
    );
    let f32_only = linears_report(&[Act::F32], &[Act::F32], &[]);
    assert_eq!(
        routing_verdict(&f32_only, 9, 0..20, 10).reasons(),
        [format!("{failure} the 2.500e-2 near tie")]
    );
}

/// The split is a position, not a row index: a run whose rows start at position 5 changes margins
/// at its first decode row's position, 10, and not at its fifth position.
#[test]
fn the_routing_split_is_at_the_first_decode_rows_position_not_its_index() {
    let report = linears_report(&[Act::F32, int8_act()], &[int8_act()], &[]);
    for (pos, fails) in [(9, true), (10, false)] {
        let verdict = routing_verdict(&report, pos, 5..20, 5);
        assert_eq!(
            verdict.is_fail(),
            fails,
            "position {pos}: {:?}",
            verdict.reasons()
        );
    }
}

#[test]
fn a_run_with_no_decode_row_is_scored_at_the_prefills_margin_alone() {
    let report = linears_report(&[Act::F32, int8_act()], &[int8_act()], &[]);
    let positions: Vec<usize> = (0..10).collect();
    let routing = route_score(&report, 4, &positions, 10);
    assert_eq!((routing.near_tie, routing.later), (0.10 / 4.0, None));
}

/// A `route_flips` failure measures its widest counted flip, not a wider one that the looser
/// phase tolerates.
#[test]
fn a_routing_failure_measures_the_widest_flip_that_was_counted() {
    let report = linears_report(&[Act::F32, int8_act()], &[int8_act()], &[]);
    let n_expert = 4usize;
    // Position 9, prefill (0.025): a flip 0.0625 wide is counted. Position 10, decode (0.125):
    // one 0.09375 wide is tolerated. Every score is exact in f32.
    let mut scores: Vec<f32> = (0..20).flat_map(|_| [0.5, 0.4375, 0.125, 0.125]).collect();
    scores[10 * n_expert + 1] = 0.40625;
    let reference = Routing {
        layers: vec![0],
        n_used: 1,
        n_expert,
        ids: vec![0; 20],
        scores,
    };
    let mut test = reference.clone();
    test.ids[9] = 1;
    test.ids[10] = 1;
    let positions: Vec<usize> = (0..20).collect();
    let mut routing = route_score(&report, n_expert, &positions, 10);
    routing.add(&reference, &test).unwrap();
    assert_eq!((routing.widest_flip(), routing.misses.len()), (0.09375, 1));
    let empty = Scored {
        first: RunScore::new(ShadowClass::near_tie_for_phase(&report, First)),
        prefill: RunScore::new(ShadowClass::near_tie_for_phase(&report, Prefill)),
        decode: RunScore::new(ShadowClass::near_tie_for_phase(&report, Decode)),
    };
    let verdict = evaluate_prompt(&report, &empty, &empty, Some(routing), None);
    let measured: Vec<f64> = verdict
        .structured_failures()
        .iter()
        .filter_map(|f| match f {
            ShadowFailure::Numeric {
                metric: "route_flips",
                measured,
                ..
            } => Some(*measured),
            _ => None,
        })
        .collect();
    assert_eq!(measured, [0.0625]);
}

#[test]
#[should_panic(expected = "the report names one routing margin")]
fn a_routing_score_with_two_margins_has_no_one_line_report() {
    let report = linears_report(&[Act::F32, int8_act()], &[int8_act()], &[]);
    let positions: Vec<usize> = (0..20).collect();
    let _ = route_score(&report, 4, &positions, 10).report();
}
