//! The int8 families of the per-kernel GPU harness: the dp4a GEMVs
//! (`native_mmv_mrow`, the decode and multi-row int8 tier), the dense `mmq` GEMM, the dp4a K-quant
//! GEMM (`native_gemm_dp4a_*`) and the int8 cooperative-matrix GEMM (`native_gemm_i8cm_*`), over
//! Q4_0, Q8_0, Q4_K and Q6_K weights. Each case runs one `Op::Linear` through the adapter, as the
//! float families do, checks the one tagged kernel it dispatched and holds the output to an f64
//! reference.
//!
//! **The inputs hold the GEMM apart from the quantizer.** Every activation block is `code · d`
//! for an f16 scale `d` and int8 codes one of which is ±127, so the plain quantizer
//! (`quant_q8.comp`, [`emulate::quantize`]) gives back exactly those codes and that scale: its
//! largest magnitude is `127·d`, its scale that over 127 exactly, and each element over that
//! scale its code exactly, which rounds to itself. Its stored block sum is the integer sum of
//! its codes, the same in every order. The quantizer still runs on the GPU, as the routing has it;
//! on these inputs it has nothing to round, so whatever the case measures is the GEMM's.
//! [`the_activations_are_a_fixed_point_of_the_plain_quantizer`] checks the fixed point.
//!
//! **The reference** is the descriptor's shape in f64: the tag's quantizer applied to the
//! activations (the codes, the f16 scale `dA` and, where the descriptor says
//! [`MinSum::Stored`], the block sum `sA`, the scale times the stored code sum), and the weight
//! decoded into its integer codes and scales ([`decode`], from the GGUF layouts and checked
//! against the host dequant). Per 32-element block, `dA·(s₀·I₀ + s₁·I₁) − m·sA`, where `Iₕ` is
//! the exact integer dot of a 16-element half, `sₕ` its weight scale (one scale for both halves,
//! except Q6_K's two) and `m` the weight's block minimum (Q4_K's `dmin·mn`). The symmetric
//! formats' kernels have no minimum term, so the reference takes none either and never reads their
//! stored sum.
//!
//! **The bound.** The integer dots are exact, and so are the weight scales and minima the kernels
//! form (`d·sc` and `dmin·mn`, an f16 times a small integer). What rounds is the per-block scale
//! multiply and the f32 accumulate across blocks. Count each scaled half (or each block, for a
//! format with one scale) and each minimum term as a leaf: a kernel forms a leaf with at most
//! [`INT8_LEAF_MULTIPLIES`] rounded multiplies, and adds the leaves in some order, which is at
//! most `leaves − 1` more roundings on any one leaf. So an output lies within
//! `γ(leaves − 1 + INT8_LEAF_MULTIPLIES)·Σ|leaf|` of the reference (Higham §3.1, §4.2), and the
//! check is [`infr_testkit::bound`]'s with that count in place of `k` ([`bound_k`]): `BOUND_FACTOR`
//! times it, the factor again the margin for contraction into an fma. A block is one leaf or two
//! where a float kernel's is 32 products, so the bound is far tighter than the float GEMMs'.
//!
//! A residual build adds its residual to the reduced sum: one more leaf, and one more rounding on
//! each of the others, so a case with a residual counts one more ([`Evaluated::add_residual`]).
//!
//! **The floor** is the RMS of a host f32 evaluation of the same leaves in the kernel's own shape,
//! [`Int8Order`] (read from each shader, [`int8_order_of`]): how the kernel forms each block's
//! term ([`Term`]: which multiplies round, which are fused, whether a two-scale block's halves are
//! added to the accumulator one by one) and how it spreads the blocks over lanes ([`Lanes`]:
//! sequential, or strided lanes summed by RADV's subgroup tree). That is one driver's choice:
//! Vulkan lets a driver contract `a·b + c` into an fma or not, GLSL lets one round an `fma()` the
//! source writes as two operations, and RADV reassociates Q4_K's minimum term where NVIDIA's
//! driver keeps it as written. So each case also evaluates the other forms of its term that the
//! harness enumerates ([`Form`], listed by [`candidates`]: each multiply-add contracted or not,
//! Q4_K's minimum term taken after or as written, the scaled dot's product reassociated; not
//! every reassociation GLSL allows, nor the lanes' tree, docs/backlog/per-kernel-int8-cases.md)
//! and checks that each keeps its RMS within `RMS_MULTIPLE` times the adopted floor's
//! ([`super::moe::conforming_floors`]), as the MoE cases do. `measure_reduction_orders` shows how
//! a device associates a term's adds, on inputs whose leaves are exact, so it shows neither which
//! multiply-adds it contracts nor which form it takes; `int8_mmv_reproduces_its_order_bit_for_bit`
//! does that for the GEMVs.
//!
//! **What runs where.** Every case is device-independent by its pinned tuning parameters and says
//! which kernel it must dispatch. A family whose tier the device lacks (the GEMVs and the dp4a
//! GEMMs need an accelerated packed int8 dot; the int8 coopmat GEMM needs cooperative matrices and
//! a recognised accumulator layout) prints SKIPPED with why; one that runs any case runs them all.
//! The int8 coopmat cases expect the RDNA3 builds; a device that takes the RDNA4 (`_gfx12`) twins
//! prints the family as skipped, since those have no case yet.
//!
//! **Planted faults** ([`a_planted_wrong_activation_scale_exceeds_the_bound`],
//! [`a_planted_swapped_block_order_exceeds_the_bound`]) run the real kernel on activations
//! altered as the fault would alter what the GEMM reads, and score the output against the
//! unaltered reference; neither edits a shader.

use super::elementwise::backend;
use super::moe::{FUSED, Floors, WRITTEN, conforming_floors, forms_note, order_figures};
use super::{
    LONG_K, Lcg, LinearRun, N, Run, SAMPLED_ROWS, X_DECADES, assert_built_stems_are_cased,
    assert_most_round, check_dispatch, rounded_of, run_linear, run_linear_add,
};
use crate::precision::Q8_PLAIN;
use crate::precision_table::{TABLE, row_of};
use half::f16;
use infr_core::emulate::order::{
    BlockTerm, Form, HalfFused, Int8Order, Lanes, Term, WBlock, block_terms, decode, f16_at,
    int8_dot_in_form, int8_dot_in_order,
};
use infr_core::emulate::{self, BLOCK, Quantized};
use infr_core::precision::{Act, Int8Block, Int8Variant, MinSum, Precision, ScaleType, Weight};
use infr_core::tensor::DType;
use infr_testkit::bound::{self, Score};

/// The case ids of the int8 families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 4] = ["int8_mmv", "int8_mmq", "int8_dp4a", "int8_i8cm"];

/// The weight formats the cases run: the two legacy 32-element formats, and the two K-quants a
/// quantized model carries most, one of them (Q6_K) with two scales per 32-element block.
const FORMATS: [DType; 4] = [DType::Q4_0, DType::Q8_0, DType::Q4K, DType::Q6K];

/// The most rounded multiplies any of these kernels puts on one leaf before adding it: the
/// activation scale times the weight scale, then that times the integer dot (`native_mmv_mrow`,
/// `native_gemm_mmq_*`); or the integer dot times the activation scale, then the sum of a block's
/// two scaled halves times its activation scale (Q6_K). The fma kernels round fewer.
pub(super) const INT8_LEAF_MULTIPLIES: usize = 2;

mod cases;
mod exact;
mod forms;
mod joint;
mod reference;
mod weight;

use cases::{
    DP4A_TUNE, I8CM_TUNE, Int8Case, M16_WIDTH_KEY, MMQ_TUNE, MMV_O4_MAX_IN_F, cases_of,
    mmv_m16_cases, unreachable_reason,
};
pub(super) use cases::{MMV_N, MMV_TUNE, mmv_stem};
pub(super) use exact::measure_int8_orders;
use exact::{
    encode_exact, exact_int8_inputs, int8_order_classes, order_sums, written_form_differs,
};
pub(super) use forms::{candidates, int8_order_of};
pub(super) use joint::CASE_IDS as JOINT_CASE_IDS;
use reference::{Evaluated, leaves, quantize_rows};
pub(super) use reference::{activations, bound_k};
pub(super) use reference::{evaluate, exact_and_mag};
use weight::decode_weight;
pub(super) use weight::{halves, has_min, tensor_bytes, weight_bytes};

/// What [`score_run`] found: the score against the adopted floor, the floor's order, and the
/// enumerated forms' check ([`Evaluated::conforming`](reference::Evaluated::conforming)): its
/// note and its failure, if any.
struct Scored {
    score: Score,
    order: Int8Order,
    others: String,
    fail: Option<String>,
}

/// A run's output against the reference its tag's descriptor defines, unjudged: the dispatch, the
/// bound and the RMS against the case's floor, and every enumerated form's RMS against the floor's.
/// `x` is the activations the reference is of, which a planted fault keeps while the run took
/// altered ones.
fn score_run(case: &Int8Case, run: &Run, x: &[f32], w: &[WBlock]) -> Result<Scored, String> {
    let (prec, row) = check_dispatch(&run.tags, case.stem)?;
    if !row.narrow.is_empty() {
        return Err(format!(
            "`{}` stores {:?}, which no int8 case models",
            case.stem, row.narrow
        ));
    }
    let order = int8_order_of(case.stem);
    let e = case.evaluate(&prec, x, w)?;
    let score =
        bound::score(&run.got, &e.want, &e.mag, e.bound_k, &|_| 0.0).with_floor(e.rms_of(&e.host));
    let (others, fail) = e.conforming();
    Ok(Scored {
        score,
        order,
        others,
        fail,
    })
}

/// Run every case of the family `id` on this device and hold each to its bound. A family the
/// device cannot reach is printed as skipped, with why.
fn run_int8_family(id: &'static str) {
    run_int8_cases(id, cases_of(id));
}

/// [`run_int8_family`] over `cases` of the family `id`.
fn run_int8_cases(id: &'static str, cases: Vec<Int8Case>) {
    let mut device = String::new();
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for (i, case) in cases.iter().enumerate() {
        let (x, w_bytes, w) = case.inputs();
        let r = case.run(&x, &w_bytes, case.residual().as_deref());
        // The first case's run says whether the device reaches the family at all.
        if i == 0 {
            let Some(r) = &r else {
                infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
                return;
            };
            if let Some(why) = unreachable_reason(id, r) {
                infr_testkit::note_skip(&format_args!("{id} on {}: {why}", r.device));
                return;
            }
            device.clone_from(&r.device);
        }
        let Some(r) = r else {
            panic!("{id}: no device opened for `{}`", case.label());
        };
        if let Err(why) = built_as_pinned(case, &r) {
            failures.push(format!("{}: {why}", case.label()));
        }
        match score_run(case, &r, &x, &w) {
            Ok(Scored {
                score,
                order,
                others,
                fail,
            }) => {
                let verdict = score.verdict().and_then(|()| fail.map_or(Ok(()), Err));
                say!(
                    "{id} {:<24} {:<40} {} {score}; floor order {order:?}; {others}",
                    case.label(),
                    case.stem,
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{}: {why}", case.label()));
                }
            }
            Err(why) => failures.push(format!("{}: {why}", case.label())),
        }
    }
    say!(
        "RAN {id} on {}: {} cases, worst ratio to the bound {worst:.4}, \
         worst RMS over its floor {worst_rms:.3}",
        device,
        cases.len()
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmv_matches_its_emulation() {
    run_int8_family("int8_mmv");
}

/// Whether a sixteen-row case that pins its lanes dispatched a pipeline built at them.
fn built_as_pinned(case: &Int8Case, r: &Run) -> Result<(), String> {
    let pin = case.tune.iter().find(|(key, _)| *key == M16_WIDTH_KEY);
    let Some((_, want)) = pin else {
        return Ok(());
    };
    let built: Vec<u32> = r
        .lanes
        .iter()
        .filter(|(kernel, _)| *kernel == case.stem)
        .map(|(_, lanes)| *lanes)
        .collect();
    if built.len() == 1 && built[0].to_string() == *want {
        Ok(())
    } else {
        Err(format!(
            "{} built at {built:?} lanes, not {want}",
            case.stem
        ))
    }
}

/// The sixteen-row builds at 8 lanes, whose partials add in another order than at 16 or more,
/// held to the same reference and bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmv_16_row_builds_match_their_emulation_at_8_lanes() {
    // `backend` reports a missing device itself.
    let Some(be) = backend(&[]) else {
        return;
    };
    let facts = &be.tuning_report().device;
    if facts.wave64 || !(facts.subgroup_min..=facts.subgroup_max).contains(&8) {
        infr_testkit::note_skip(&"the 8-lane int8 GEMVs: this device cannot pin 8 lanes");
        return;
    }
    drop(be);
    run_int8_cases("int8_mmv", mmv_m16_cases(8));
}

/// The sixteen-row builds at `device.sg_pref`, the width a verify batch takes,
/// whatever `mmv_mrow.m16_width` resolves to on this device.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmv_16_row_builds_match_their_emulation_at_sg_pref() {
    let Some(be) = backend(&[]) else {
        return;
    };
    let lanes = be.caps().sg_pref;
    drop(be);
    run_int8_cases("int8_mmv", mmv_m16_cases(lanes));
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmq_matches_its_emulation() {
    run_int8_family("int8_mmq");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_dp4a_matches_its_emulation() {
    run_int8_family("int8_dp4a");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_i8cm_matches_its_emulation() {
    run_int8_family("int8_i8cm");
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The case the planted faults alter: the dense `mmq` GEMM over Q4_K (a format with a minimum, so
/// the stored block sum is read too), which every device with a packed int8 dot runs.
const PLANTED: Int8Case = Int8Case {
    family: "int8_mmq",
    dtype: DType::Q4K,
    m: 64,
    k: 512,
    n: N,
    no_coopmat: true,
    tune: MMQ_TUNE,
    stem: "native_gemm_mmq_q4k_streamed",
    res: false,
};

/// The block whose activation scale the planted wrong scale replaces with the next block's.
const PLANTED_BLOCK: usize = 3;

/// Run `altered` (activations made from [`PLANTED`]'s by a fault) and check the output exceeds
/// the bound of the reference of the unaltered activations, and passes against that of the
/// altered ones, so the fault is all that differs. `None` where no device opens.
fn planted_fault(what: &str, alter: impl Fn(&[f32], &Quantized) -> Vec<f32>) -> Option<()> {
    let (x, w_bytes, w) = PLANTED.inputs();
    let k = PLANTED.k;
    let altered: Vec<f32> = x
        .chunks(k)
        .zip(
            quantize_rows(&crate::precision::int8(Q8_PLAIN), &x, k)
                .unwrap()
                .0,
        )
        .flat_map(|(row, q)| alter(row, &q))
        .collect();
    let r = run_linear(&PLANTED.linear(), &altered, &w_bytes)?;
    if let Some(why) = unreachable_reason(PLANTED.family, &r) {
        infr_testkit::note_skip(&format_args!("the planted {what} on {}: {why}", r.device));
        return Some(());
    }
    let caught = score_run(&PLANTED, &r, &x, &w)
        .unwrap_or_else(|why| panic!("the planted {what}: {why}"))
        .score;
    say!("planted {what}, against the unaltered reference: {caught}");
    let err = caught
        .verdict()
        .expect_err("the planted fault must fail its case");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    let clean = score_run(&PLANTED, &r, &altered, &w).unwrap().score;
    say!("planted {what}, against the reference of what it ran on: {clean}");
    clean
        .verdict()
        .expect("the same output is right for the activations it ran on");
    Some(())
}

/// Block [`PLANTED_BLOCK`] takes its own codes at the next block's scale, which the quantizer
/// gives back exactly, since the block holds a code of 127. That stands in for a GEMM reading the
/// scale from the next block's slot (an index off by one), but is not the same fault: planted in
/// the activations, the wrong scale moves the block's stored sum too, so the whole block term,
/// minimum included, takes it. A shader reading the wrong `dact` would scale only the dot term and
/// leave `m·sA`, and where those two terms cancel, its error is the larger; this plant is the
/// weaker test of the two.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_activation_scale_exceeds_the_bound() {
    let ran = planted_fault("wrong activation scale", |row, q| {
        let mut row = row.to_vec();
        let b = PLANTED_BLOCK;
        let codes = &q.codes[b * BLOCK..(b + 1) * BLOCK];
        for (v, &c) in row[b * BLOCK..(b + 1) * BLOCK].iter_mut().zip(codes) {
            *v = f32::from(c) * q.dact[b + 1];
        }
        row
    });
    if ran.is_none() {
        infr_testkit::note_skip(&"the planted wrong activation scale: no Vulkan device");
    }
}

/// A GEMM that takes the weight's first two blocks in the other order pairs each with the other's
/// activations: what the real kernel computes on activations whose first two blocks are swapped.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_swapped_block_order_exceeds_the_bound() {
    let ran = planted_fault("swapped block order", |row, _| {
        let mut row = row.to_vec();
        let (first, rest) = row.split_at_mut(BLOCK);
        first.swap_with_slice(&mut rest[..BLOCK]);
        row
    });
    if ran.is_none() {
        infr_testkit::note_skip(&"the planted swapped block order: no Vulkan device");
    }
}

/// A residual build that adds each output's neighbour's residual exceeds the bound: what the real
/// kernel computes on a residual rotated by one column.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_shifted_residual_exceeds_the_bound() {
    let cases = cases_of("int8_mmv");
    for case in cases.iter().filter(|c| c.res) {
        let (x, w_bytes, w) = case.inputs();
        let mut shifted = case.residual().expect("a residual case");
        shifted.rotate_left(1);
        let Some(r) = case.run(&x, &w_bytes, Some(&shifted)) else {
            infr_testkit::note_skip(&"the planted shifted residual: no Vulkan device");
            return;
        };
        if let Some(why) = unreachable_reason(case.family, &r) {
            infr_testkit::note_skip(&format_args!(
                "the planted shifted residual on {}: {why}",
                r.device
            ));
            return;
        }
        let caught = score_run(case, &r, &x, &w)
            .unwrap_or_else(|why| panic!("{}: {why}", case.label()))
            .score;
        let err = caught
            .verdict()
            .expect_err("the planted residual must fail");
        assert!(
            err.contains("its bound"),
            "caught by the bound itself: {err}"
        );
    }
}

// ─── the two-pass mmq arm's tag ───────────────────────────────────────────────────────────────

/// Pinned for the dense `mmq` tile on two codes per activation (`gemm.mmq_lo`, which the Intel Xe1
/// rows turn on): a format with no `-DACT_LO` build takes it as the plain GEMM run once per code.
const MMQ_TWO_PASS_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "true"),
    ("gemm.mmq_wide", "off"),
    ("gemm.kq_fma", "false"),
];

/// The two-pass arm of `gemm.mmq_lo` (the plain `mmq` GEMM run on each code of `quant_q8_lo`'s
/// output, the second pass added scaled) declares the two-code quantizer it reads, so the precision
/// report finds the dispatch consistent with its inputs. Q2_0 has no dense `-DACT_LO` build and
/// takes the arm with the wide tile off; the weight helper and decoder have Q2_0.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_two_pass_mmq_declares_the_two_code_quantizer() {
    let case = Int8Case {
        family: "int8_mmq",
        dtype: DType::Q2_0,
        m: 64,
        k: 512,
        n: N,
        no_coopmat: true,
        tune: MMQ_TWO_PASS_TUNE,
        stem: "native_gemm_mmq_q2_0",
        res: false,
    };
    assert!(
        crate::kernels::native_gemm_mmq_lo_spv(case.dtype, crate::kernels::LoForm::Split).is_none(),
        "{:?} has a fused two-code build, so it does not take the two-pass arm",
        case.dtype
    );
    let (x, w_bytes, _) = case.inputs();
    // `run_linear` asserts the run left no inconsistent dispatch.
    let Some(r) = run_linear(&case.linear(), &x, &w_bytes) else {
        infr_testkit::note_skip(&"the two-pass mmq tag: no Vulkan device");
        return;
    };
    if let Some(why) = unreachable_reason(case.family, &r) {
        infr_testkit::note_skip(&format_args!("the two-pass mmq tag on {}: {why}", r.device));
        return;
    }
    let (prec, _) = check_dispatch(&r.tags, case.stem)
        .unwrap_or_else(|why| panic!("the two-pass mmq run: {why}"));
    assert!(
        r.tags.iter().any(|t| t.kernel == "quant_q8_lo"),
        "the run did not quantize to two codes: {:?}",
        r.tags.iter().map(|t| t.kernel).collect::<Vec<_>>()
    );
    assert_eq!(prec, crate::precision::int8(crate::precision::Q8_TWO_CODE));
    say!(
        "the two-pass mmq on {} declares {prec:?}, consistent with its quantizer",
        r.device
    );
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// Every width of every order class whose format has a minimum term tells the term's two
/// associations apart on its exact inputs, so the measurement's match there is evidence of which
/// one the kernel takes. The exceptions are [`WRITE_THE_MIN_AS_AN_FMA`]'s families while their
/// stems are modelled as [`Term::FmaScaledThenMin`] ([`writes_the_min_as_an_fma`]): their sources
/// write the minimum as a second fma after the scaled dot and so leave the compiler no
/// association to choose; every other class with a minimum must be checked, so one whose stem is
/// moved off [`Term::ScaledThenMinusMin`] fails here by name.
#[test]
fn every_q4k_order_width_tells_the_two_associations_apart() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let mut unchecked = Vec::new();
    for (class, case, ks) in int8_order_classes() {
        for &k in ks {
            let case = Int8Case { k, ..case };
            let (x, _, w) = exact_int8_inputs(&case);
            match written_form_differs(&case, &prec, &x, &w) {
                Ok(Some(_)) => {}
                Ok(None) if has_min(case.dtype) && !writes_the_min_as_an_fma(&case) => {
                    unchecked.push(format!("{class} (`{}` k={k})", case.stem));
                }
                Ok(None) => {}
                Err(why) => panic!("{class}: {why}"),
            }
        }
    }
    assert!(
        unchecked.is_empty(),
        "classes with a minimum term whose associations went unchecked: {}",
        unchecked.join(", ")
    );
}

/// Fails unless the inputs of every class of `family` in the int8 measurement make most sums of the
/// first [`SAMPLED_ROWS`] rows round, at every width, in the order the class is modelled in.
fn assert_int8_inputs_round(family: &str) {
    let prec = crate::precision::int8(Q8_PLAIN);
    let mut checked = 0;
    for (class, case, ks) in int8_order_classes() {
        if case.family != family {
            continue;
        }
        for &k in ks {
            let case = Int8Case { k, ..case };
            let (x, _, w) = exact_int8_inputs(&case);
            let rows = case.m.min(SAMPLED_ROWS);
            let sums = order_sums(&case, &prec, &x[..rows * k], &w)
                .unwrap_or_else(|e| panic!("{class}: {e}"));
            assert_eq!(sums.len(), rows * case.n, "{class} k={k}");
            assert_most_round(
                rounded_of(sums),
                rows * case.n,
                &format!("{class} (`{}` k={k})", case.stem),
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no class of `{family}` was checked");
}

/// The int8 families the tests below check the measurement's inputs of.
const ORDER_FAMILIES: [&str; 4] = ["int8_mmv", "int8_mmq", "int8_dp4a", "int8_i8cm"];

#[test]
fn every_int8_order_class_is_of_a_checked_family() {
    for (class, case, _) in int8_order_classes() {
        assert!(ORDER_FAMILIES.contains(&case.family), "{class}");
    }
}

#[test]
fn the_inputs_of_every_measured_int8_gemv_order_make_most_sums_round() {
    assert_int8_inputs_round("int8_mmv");
}

#[test]
fn the_inputs_of_every_measured_int8_mmq_order_make_most_sums_round() {
    assert_int8_inputs_round("int8_mmq");
}

#[test]
fn the_inputs_of_every_measured_int8_dp4a_order_make_most_sums_round() {
    assert_int8_inputs_round("int8_dp4a");
}

#[test]
fn the_inputs_of_every_measured_int8_coopmat_order_make_most_sums_round() {
    assert_int8_inputs_round("int8_i8cm");
}

/// The int8 families whose shaders write a block's minimum term as an fma of its own after the
/// scaled dot (`native_gemm_dp4a_kq`, `native_gemm_i8cm_kq` through `kq_stage.glsl`), the order
/// [`Term::FmaScaledThenMin`] models.
const WRITE_THE_MIN_AS_AN_FMA: [&str; 2] = ["int8_dp4a", "int8_i8cm"];

/// Whether `case` is one of [`WRITE_THE_MIN_AS_AN_FMA`]'s families and its stem is still modelled
/// that way: a stem of those families moved to another term is checked like any other.
fn writes_the_min_as_an_fma(case: &Int8Case) -> bool {
    WRITE_THE_MIN_AS_AN_FMA.contains(&case.family)
        && int8_order_of(case.stem).term == Term::FmaScaledThenMin
}

/// Every case's kernel is built, has an order, and its row names the case's family and allows the
/// plain quantizer's descriptor; every family has cases.
#[test]
fn every_int8_case_expects_a_built_stem_whose_row_names_its_family() {
    for id in CASE_IDS {
        let cases = cases_of(id);
        assert!(!cases.is_empty(), "{id} has no cases");
        for case in cases {
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&case.stem),
                "{}: `{}` is not a built stem",
                case.label(),
                case.stem
            );
            let row = row_of(TABLE, case.stem).unwrap();
            assert_eq!(
                row.case,
                Some(id),
                "{}: `{}`'s row",
                case.label(),
                case.stem
            );
            assert!(
                row.allowed.contains(&crate::precision::int8(Q8_PLAIN)),
                "`{}`'s row does not allow the plain quantizer",
                case.stem
            );
            int8_order_of(case.stem);
        }
    }
    for (_, case, _) in int8_order_classes() {
        assert!(cases_of(case.family).iter().any(|c| c.stem == case.stem));
    }
}

/// Every built one-row GEMV stem has a case that dispatches it.
#[test]
fn every_one_row_gemv_build_has_a_case() {
    assert_built_stems_are_cased(
        |stem| stem.starts_with("native_mmv_mrow_") && stem.split('_').any(|part| part == "m1"),
        cases_of("int8_mmv").iter().map(|c| c.stem),
    );
}

/// [`decode_weight`] is the host dequant: each element's `s·q − m`, exact in f64, rounds to the f32 the
/// host dequant gives (equal as values: a zero may differ in sign), for every format on varied
/// scales; and the Q6_K and Q4_K encoders the measurement uses give back their codes, scales and
/// minimums.
#[test]
fn the_weight_decomposition_is_the_host_dequant() {
    for dtype in FORMATS
        .into_iter()
        .chain([DType::Q5_0, DType::Q2_0, DType::Pq2_0])
        .chain([DType::Q5K, DType::Q4_1, DType::Q5_1])
    {
        let bytes = weight_bytes(dtype, 4 * 256, 7);
        let want = infr_testkit::dequant_oracle(dtype, &bytes);
        let blocks = decode_weight(dtype, &bytes);
        assert_eq!(blocks.len() * BLOCK, want.len());
        for (b, wb) in blocks.iter().enumerate() {
            for e in 0..BLOCK {
                let v = f64::from(wb.s[e / 16]) * f64::from(wb.q[e]) - f64::from(wb.m);
                let w = want[b * BLOCK + e];
                // Equal as values: a zero code under a negative scale is -0 here, +0 there.
                assert_eq!(
                    v as f32, w,
                    "{dtype:?} block {b} element {e}: {v} against {w}"
                );
            }
        }
        assert!(
            blocks.iter().any(|b| b.s[0] != blocks[0].s[0]),
            "{dtype:?}: the scales vary"
        );
    }
    let q: Vec<i8> = (0..512).map(|i| (i % 64) as i8 - 32).collect();
    let back: Vec<i8> = decode(DType::Q6K, &encode_exact(DType::Q6K, &q, |_| (1, 1)))
        .iter()
        .flat_map(|b| b.q)
        .collect();
    assert_eq!(back, q);
    let q: Vec<i8> = (0..512).map(|i| (i % 16) as i8).collect();
    let scale_min = |b: usize| ((b % 15) as u8 + 1, (b % 13) as u8);
    let back = decode(DType::Q4K, &encode_exact(DType::Q4K, &q, scale_min));
    for (b, wb) in back.iter().enumerate() {
        let (sc, mn) = scale_min(b);
        assert_eq!(wb.q[..], q[b * BLOCK..(b + 1) * BLOCK], "Q4_K block {b}");
        assert_eq!(
            (wb.s, wb.m),
            ([f32::from(sc); 2], f32::from(mn)),
            "Q4_K block {b}"
        );
    }
}

/// The activations of every case, and the measurement's, are a fixed point of the plain
/// quantizer: it gives back the codes and scales they were built from, and its stored scale is
/// the block's largest magnitude over 127 exactly.
#[test]
fn the_activations_are_a_fixed_point_of_the_plain_quantizer() {
    let mut checked = 0;
    let mut cases: Vec<(Int8Case, Vec<f32>)> = Vec::new();
    for id in CASE_IDS {
        for case in cases_of(id) {
            cases.push((case, case.inputs().0));
        }
    }
    for (_, case, _) in int8_order_classes() {
        cases.push((case, exact_int8_inputs(&case).0));
    }
    for (case, x) in cases {
        for row in x.chunks(case.k) {
            let q = emulate::quantize(Q8_PLAIN, row).unwrap();
            for (b, blk) in row.chunks(BLOCK).enumerate() {
                let d = q.dact[b];
                let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
                assert_eq!(d, amax / 127.0, "{}: block {b}'s scale", case.label());
                for (e, &v) in blk.iter().enumerate() {
                    assert_eq!(
                        f32::from(q.codes[b * BLOCK + e]) * d,
                        v,
                        "{}: block {b} element {e}",
                        case.label()
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 1000, "{checked} blocks checked");
}

/// Every enumerated form of every term ([`candidates`]) sums small-integer leaves exactly, and
/// the lane layouts differ from one another where rounding shows.
#[test]
fn the_int8_orders_are_sums_and_differ_where_rounding_shows() {
    let terms = |big: f32| -> Vec<BlockTerm> {
        (0..128usize)
            .map(|b| BlockTerm {
                da: if b == 0 { big } else { 1.0 },
                sa: (b % 5) as f32,
                s: [1.0, if b % 2 == 0 { 1.0 } else { 2.0 }],
                m: (b % 3) as f32,
                i: [(b % 7) as i32 - 3, (b % 11) as i32 - 5],
            })
            .collect()
    };
    let lanes = [Lanes::Sequential, Lanes::Strided(16), Lanes::Strided(64)];
    let two_scale = [
        Term::HalvesThenScale,
        Term::HalvesEachAdded,
        Term::FmaHalves,
    ];
    for l in lanes {
        // The two-scale terms take no minimum, so their sum is the halves' alone.
        for term in two_scale {
            let t: Vec<BlockTerm> = terms(1.0)
                .iter()
                .map(|&t| BlockTerm { m: 0.0, ..t })
                .collect();
            let want: f64 = t
                .iter()
                .map(|t| {
                    f64::from(t.s[0]) * f64::from(t.i[0]) + f64::from(t.s[1]) * f64::from(t.i[1])
                })
                .sum();
            for &(name, form) in candidates(term, false) {
                let got = int8_dot_in_form(l, form, &t);
                assert_eq!(f64::from(got), want, "{l:?} {term:?} {name}");
            }
        }
        // The one-scale terms read one scale for the whole block.
        for term in [Term::ScaledThenMinusMin, Term::FmaScaledThenMin] {
            let t: Vec<BlockTerm> = terms(1.0)
                .iter()
                .map(|&t| BlockTerm {
                    s: [t.s[0]; 2],
                    ..t
                })
                .collect();
            let want: f64 = t
                .iter()
                .map(|t| {
                    f64::from(t.s[0]) * f64::from(t.i[0] + t.i[1])
                        - f64::from(t.m) * f64::from(t.sa)
                })
                .sum();
            for &(name, form) in candidates(term, true) {
                let got = int8_dot_in_form(l, form, &t);
                assert_eq!(f64::from(got), want, "{l:?} {term:?} {name}");
            }
        }
    }
    let hard = terms(3.0e7);
    let sums: Vec<u32> = lanes
        .iter()
        .map(|&lanes| {
            int8_dot_in_order(
                Int8Order {
                    lanes,
                    term: Term::HalvesThenScale,
                },
                &hard,
            )
            .to_bits()
        })
        .collect();
    assert!(
        sums.iter().any(|&b| b != sums[0]),
        "every lane layout summed the hard case alike"
    );
}

/// The margins on the host: on every family's first case, each kernel's modelled f32 sum is inside
/// the bound, while the host emulation of each planted fault (the same sum over the altered
/// activations, scored against the unaltered reference) is over it.
#[test]
fn the_host_models_pass_the_bound_and_the_planted_faults_on_the_host_do_not() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let eval = |case: &Int8Case, x: &[f32], w: &[WBlock]| case.evaluate(&prec, x, w).unwrap();
    for id in CASE_IDS {
        let case = cases_of(id)[0];
        let (x, _, w) = case.inputs();
        let e = eval(&case, &x, &w);
        let s = bound::score(&e.host, &e.want, &e.mag, e.bound_k, &|_| 0.0);
        assert!(s.worst_ratio <= 1.0, "{} {}: {s}", case.label(), case.stem);
    }
    let (x, _, w) = PLANTED.inputs();
    let k = PLANTED.k;
    let base = eval(&PLANTED, &x, &w);
    let rows = quantize_rows(&prec, &x, k).unwrap().0;
    let wrong_scale: Vec<f32> = x
        .chunks(k)
        .zip(&rows)
        .flat_map(|(row, q)| {
            let mut row = row.to_vec();
            let b = PLANTED_BLOCK;
            for e in 0..BLOCK {
                row[b * BLOCK + e] = f32::from(q.codes[b * BLOCK + e]) * q.dact[b + 1];
            }
            row
        })
        .collect();
    let swapped: Vec<f32> = x
        .chunks(k)
        .flat_map(|row| {
            let mut row = row.to_vec();
            let (first, rest) = row.split_at_mut(BLOCK);
            first.swap_with_slice(&mut rest[..BLOCK]);
            row
        })
        .collect();
    for (what, altered) in [
        ("wrong activation scale", wrong_scale),
        ("swapped block order", swapped),
    ] {
        let faulty = eval(&PLANTED, &altered, &w);
        let s = bound::score(&faulty.host, &base.want, &base.mag, base.bound_k, &|_| 0.0);
        say!("host {what}: {s}");
        assert!(s.worst_ratio > 1.0, "{what}: {s}");
    }
}

/// Every int8 case's enumerated forms ([`candidates`]) keep their host RMS within `RMS_MULTIPLE`
/// times the adopted floor's on the case's own inputs
/// ([`Evaluated::conforming`](reference::Evaluated::conforming), which the GPU families also
/// apply). Each form's moved outputs are printed, and the forms must move outputs somewhere, so
/// the ratios measure something. Red if an enumerated form, which a conforming driver may take
/// (the MX550's driver keeps Q4_K's minimum term as written), would fail the RMS against the floor
/// while correct.
#[test]
fn every_enumerated_int8_form_stays_within_the_multiple_of_the_floor() {
    let prec = crate::precision::int8(Q8_PLAIN);
    let (mut checked, mut moved) = (0, 0);
    for id in CASE_IDS {
        for case in cases_of(id) {
            let (x, _, w) = case.inputs();
            let e = case.evaluate(&prec, &x, &w).unwrap();
            let figures = order_figures(&e.host, &e.floors[1..]);
            moved += figures.iter().filter(|&&(_, d, _)| d > 0).count();
            let figures: Vec<String> = figures
                .iter()
                .map(|(form, d, n)| format!("{form} {d}/{n}"))
                .collect();
            let (note, fail) = e.conforming();
            say!(
                "{id} {:<24} {:<40} {note}; outputs moved off the floor: {}",
                case.label(),
                case.stem,
                figures.join(", ")
            );
            assert!(
                fail.is_none(),
                "{} `{}`: {}",
                case.label(),
                case.stem,
                fail.unwrap()
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no int8 case was checked");
    assert!(moved > 0, "no enumerated form moved any output");
}

/// [`bound_k`] for a case is the leaf count less one plus [`INT8_LEAF_MULTIPLIES`]: a leaf per
/// block, one more for a second scale or a minimum, so a small fraction of the dot product's
/// length, which the float families' bound counts.
#[test]
fn the_int8_bound_counts_leaves_not_elements() {
    assert_eq!(leaves(DType::Q4K, 512), 32);
    assert_eq!(leaves(DType::Q6K, 512), 32);
    assert_eq!(leaves(DType::Q8_0, 512), 16);
    assert_eq!(bound_k(leaves(DType::Q4_0, 512)), 15 + INT8_LEAF_MULTIPLIES);
    for dtype in FORMATS {
        for k in [512, LONG_K] {
            assert!(bound_k(leaves(dtype, k)) * 8 < k, "{dtype:?} k={k}");
        }
    }
}

/// [`MMV_TUNE`]'s pinned four-output width is [`MMV_O4_MAX_IN_F`], which [`mmv_stem`] and the
/// GEMV order classes assume, and a GEMV case sits on each side of it.
#[test]
fn the_pinned_gemv_width_is_the_one_the_stems_assume() {
    let pinned = MMV_TUNE
        .iter()
        .find(|(key, _)| *key == "mmv_mrow.o4_max_in_f")
        .map(|(_, v)| v.parse::<usize>().expect("a width"));
    assert_eq!(pinned, Some(MMV_O4_MAX_IN_F));
    let ks: Vec<usize> = cases_of("int8_mmv").iter().map(|c| c.k).collect();
    assert!(ks.contains(&MMV_O4_MAX_IN_F) && ks.iter().any(|&k| k < MMV_O4_MAX_IN_F));
}
