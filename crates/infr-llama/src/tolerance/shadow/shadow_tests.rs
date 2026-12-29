use super::ShadowClass::{F16Operand, F32, Int8, Kv8};
use super::*;
use crate::seam::Routing;
use crate::tolerance::metrics::{RowScore, RunScore};
use crate::tolerance::offsets::OffsetPhase::{Decode, First, Prefill};
use infr_core::DType;
use infr_core::precision::{
    Acc, Act, DispatchTag, Int8Block, Int8Quant, Int8Variant, MinSum, OpRole, Part, Phase,
    Precision, QRound, ScaleType, Weight,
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
        denoise: RunScore::new(near_d),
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

    // 5. Mixed Linear data types inside one phase fails (even at zero KL).
    let mixed_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Prefill, 1, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let fail_mixed = evaluate_prompt(
        &mixed_rep,
        &make_scored(near, near, 0.0, true),
        &zero_off,
        None,
        None,
    );
    assert!(fail_mixed.is_fail());
    assert!(
        fail_mixed
            .reasons()
            .iter()
            .any(|r| r.contains("mixed Linear data types") && r.contains("prefill")),
        "{:?}",
        fail_mixed.reasons()
    );
    // Prefill mixed failure is emitted once (not duplicated for both `first` and `prefill`).
    assert_eq!(
        fail_mixed
            .reasons()
            .iter()
            .filter(|r| r.contains("mixed Linear"))
            .count(),
        1
    );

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
        denoise: RunScore::new(near),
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
            denoise: RunScore::new(near_d),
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
        denoise: RunScore::new(near),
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

    // Block-diffusion run: 1 frontier decode row + >= MIN_TOP1_SCORED denoise rows passes
    // anti-vacuity (denoise is checked instead of decode); too few denoise rows fails.
    let denoise_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Denoise, 0, Act::F32, "native_gemm_fma"),
        ],
        &[],
        &[],
    );
    let dg_ok = Scored {
        first: make_phase_score(near, 2, 0.0, 1.0, true),
        prefill: make_phase_score(near, MIN_TOP1_SCORED, 0.0, 1.0, true),
        decode: make_phase_score(near, 1, 0.0, 1.0, true),
        denoise: make_phase_score(near, MIN_TOP1_SCORED, 0.0, 1.0, true),
    };
    let v_dg = evaluate_prompt(&denoise_rep, &dg_ok, &dg_ok, None, None);
    assert!(v_dg.is_pass(), "{v_dg:?}");
    let run_dg = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_dg)], true);
    assert_eq!(run_dg.status, ShadowRunStatus::Pass, "{run_dg:?}");

    let dg_vacuous = Scored {
        denoise: make_phase_score(near, 4, 0.0, 1.0, true),
        ..dg_ok.clone()
    };
    let v_dg_vac = evaluate_prompt(&denoise_rep, &dg_vacuous, &dg_vacuous, None, None);
    let run_dg_vac = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_dg_vac)], true);
    assert_eq!(run_dg_vac.status, ShadowRunStatus::Fail);
    assert!(
        run_dg_vac
            .vacuity_failures
            .iter()
            .any(|f| f.contains("shadow denoise")),
        "{:?}",
        run_dg_vac.vacuity_failures
    );

    // Mixed Linear types in Phase::Denoise fail `evaluate_prompt` and `route_near_tie_share`
    // reflects a coarser denoise phase.
    let mixed_denoise_rep = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Denoise, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Denoise, 1, int8_act(), "mmq"),
        ],
        &[],
        &[],
    );
    assert_eq!(
        ShadowClass::for_phase(&mixed_denoise_rep, OffsetPhase::Denoise),
        ShadowClass::Int8
    );
    assert_eq!(
        ShadowClass::route_near_tie_share(&mixed_denoise_rep),
        floor(ShadowClass::Int8, OffsetPhase::Decode).route_near_tie_share
    );
    let near_i8 = floor(ShadowClass::Int8, OffsetPhase::Denoise).near_tie;
    let dg_i8 = Scored {
        denoise: make_phase_score(near_i8, MIN_TOP1_SCORED, 0.0, 1.0, true),
        ..dg_ok
    };
    let v_mixed = evaluate_prompt(&mixed_denoise_rep, &dg_i8, &dg_i8, None, None);
    assert!(v_mixed.is_fail());
    assert!(
        v_mixed
            .reasons()
            .iter()
            .any(|r| r.contains("denoise") && r.contains("mixed Linear")),
        "{:?}",
        v_mixed.reasons()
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
        denoise: RunScore::new(near),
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
