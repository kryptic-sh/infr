//! The dense `mmq` tiles that sum two int8 codes per activation as one integer
//! (`gemm.mmq_lo_joint`, the `_lo_joint` builds of the 64×64 and the 128×64 tile), held to an f64
//! reference like the other int8 cases (the [`super`] doc has the frame).
//!
//! **The inputs.** A block is `d·(c₁ + c₂/254)` for an f16 scale `d`, first codes `c₁` and second
//! codes `c₂`, so the two-code quantizer (`quant_q8.comp -DLO`) has real second codes to give
//! back. It gives back exactly those: `|c₂|` stays under half a step by a margin no rounding of
//! the activation or of the reciprocal closes, and the largest element sits a third of an f16 unit
//! below `127·d`, so the scale rounds up to `d` whatever the last bit of its division is.
//! [`the_two_code_activations_come_back_as_their_codes`] checks it on the emulation.
//!
//! **The reference.** With `I₁`, `I₂` the integer dots of a weight block with each code, a scaled
//! leaf is `dA·s·(254·I₁ + I₂)/254` (Q6_K has one per 16-element half) and a minimum leaf
//! `m·(sA + dA·sLo/254)`, where `sA = dA·Σc₁` is the quantizer's scaled first-code sum and `sLo`
//! is the second codes' sum.
//!
//! **The bound.** The integer `254·I₁ + I₂` is exact, and its conversion rounds where it passes
//! 2²⁴ (Q5_K, Q5_1 and Q8_0 reach it). A scaled leaf rounds at the constant `1/254`, its product
//! with `dA`, the product with `s`, the conversion and the last product; a minimum leaf's remainder
//! part at the constant, its two products, the add to `sA` and the product with `m`. That is
//! [`JOINT_LEAF_ROUNDINGS`] either way, where the one-code kernels round
//! [`INT8_LEAF_MULTIPLIES`](super::INT8_LEAF_MULTIPLIES) times; the adds count as there. The
//! magnitude of a minimum leaf sums its two parts', since the kernel adds them before scaling.
//!
//! **The floor** is the source's arithmetic in f32, and the forms are the one-code `mmq` kernels'
//! ([`candidates`]): past the block's scale and sum the shaders are the same.

use super::*;
use crate::kernels::{LoForm, MmqWideTile, mmq_wide_shared_bytes};
use crate::precision::Q8_TWO_CODE;
use crate::recorder::QUANT_Q8_LO_DIV;

/// The case id of the joint two-code tiles, as their table row names it.
pub(in crate::kernel_precision) const CASE_IDS: [&str; 1] = ["int8_mmq_joint"];

/// The roundings on one leaf before it is added (the module doc counts them).
const JOINT_LEAF_ROUNDINGS: usize = 5;

/// The 64×64 tile on two codes per activation, summed jointly.
const JOINT_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "true"),
    ("gemm.mmq_lo_joint", "true"),
    ("gemm.mmq_wide", "off"),
    ("gemm.kq_fma", "false"),
];

/// [`JOINT_TUNE`] on the 128×64 tile.
const JOINT_WIDE_TUNE: &[(&str, &str)] = &[
    ("gemm.dp4a_kq", "false"),
    ("gemm.mmq_lo", "true"),
    ("gemm.mmq_lo_joint", "true"),
    ("gemm.mmq_wide", "128x64"),
    ("gemm.mmq_wide_min_m", "65"),
    ("gemm.kq_fma", "false"),
];

/// The formats of the 64×64 tile's joint builds, and their stems.
const STEMS: [(DType, &str); 7] = [
    (DType::Q4K, "native_gemm_mmq_q4k_lo_joint"),
    (DType::Q5K, "native_gemm_mmq_q5k_lo_joint"),
    (DType::Q6K, "native_gemm_mmq_q6k_lo_joint"),
    (DType::Q5_0, "native_gemm_mmq_q5_0_lo_joint"),
    (DType::Q8_0, "native_gemm_mmq_q8_0_lo_joint"),
    (DType::Q4_1, "native_gemm_mmq_q4_1_lo_joint"),
    (DType::Q5_1, "native_gemm_mmq_q5_1_lo_joint"),
];

/// The formats of the 128×64 tile's joint builds, and their stems.
const WIDE_STEMS: [(DType, &str); 6] = [
    (DType::Q4K, "native_gemm_mmq_wide_q4k_128x64_lo_joint"),
    (DType::Q5K, "native_gemm_mmq_wide_q5k_128x64_lo_joint"),
    (DType::Q6K, "native_gemm_mmq_wide_q6k_128x64_lo_joint"),
    (DType::Q5_0, "native_gemm_mmq_wide_q5_0_128x64_lo_joint"),
    (DType::Q5_1, "native_gemm_mmq_wide_q5_1_128x64_lo_joint"),
    (DType::Q8_0, "native_gemm_mmq_wide_q8_0_128x64_lo_joint"),
];

/// Every joint build at a whole row tile, a ragged one and the long dot product. The 130 rows
/// leave the 128-row tile's second row tile mostly past the activations, which are padded to 64
/// rows only.
fn joint_cases() -> Vec<Int8Case> {
    let case = |(dtype, stem), (m, k), tune| Int8Case {
        family: CASE_IDS[0],
        dtype,
        m,
        k,
        n: N,
        no_coopmat: true,
        tune,
        stem,
        res: false,
    };
    let mut out = Vec::new();
    for build in STEMS {
        for shape in [(64, 512), (130, 512), (64, LONG_K)] {
            out.push(case(build, shape, JOINT_TUNE));
        }
    }
    for build in WIDE_STEMS {
        for shape in [(128, 512), (130, 512), (128, LONG_K)] {
            out.push(case(build, shape, JOINT_WIDE_TUNE));
        }
    }
    out
}

/// Activations built from two codes each, and what they were built from: per 32-element block the
/// scale, per element the codes.
struct TwoCodes {
    x: Vec<f32>,
    d: Vec<f32>,
    first: Vec<i8>,
    second: Vec<i8>,
}

/// The second code of a block's largest element, with the sign that takes it below `127·d`: it
/// puts the scale's quotient at `d·(1 − 3.1e-4)`, under one f16 unit (at least 4.9e-4) below `d`.
const TOP_SECOND: i32 = -10;

/// The largest second code of the other elements: 7 short of the 127 that is half a first step.
const MAX_SECOND: i32 = 120;

fn two_codes(m: usize, k: usize, seed: u64) -> TwoCodes {
    let mut rng = Lcg::new(seed);
    let blocks = m * k / BLOCK;
    let zero_block = (m.min(2) - 1) * k / BLOCK + 1;
    let mut t = TwoCodes {
        x: Vec::with_capacity(m * k),
        d: Vec::with_capacity(blocks),
        first: Vec::with_capacity(m * k),
        second: Vec::with_capacity(m * k),
    };
    for b in 0..blocks {
        let d = f16::from_f32(rng.value(true, X_DECADES) / 127.0).to_f32();
        let top = (rng.bits() % BLOCK as u64) as usize;
        let d = if b == zero_block { 0.0 } else { d };
        t.d.push(d);
        for e in 0..BLOCK {
            let mut within = |max: i32| (rng.bits() % (2 * max as u64 + 1)) as i32 - max;
            let (mut c1, mut c2) = (within(126), within(MAX_SECOND));
            if e == top {
                let sign = if c1 < 0 { -1 } else { 1 };
                (c1, c2) = (127 * sign, TOP_SECOND * sign);
            }
            if b == zero_block {
                (c1, c2) = (0, 0);
            }
            t.first.push(c1 as i8);
            t.second.push(c2 as i8);
            t.x.push(element(d, c1 as i8, c2 as i8));
        }
    }
    t
}

/// `d·(c₁ + c₂/254)`, rounded once.
fn element(d: f32, c1: i8, c2: i8) -> f32 {
    (f64::from(d) * (f64::from(c1) + f64::from(c2) / f64::from(QUANT_Q8_LO_DIV))) as f32
}

/// A case's activations with what they were built from, its weight tensor's bytes, and its weight
/// rows decoded.
fn inputs(case: &Int8Case) -> (TwoCodes, Vec<u8>, Vec<WBlock>) {
    let seed = (case.m * 131 + case.k * 7 + case.n) as u64 ^ ((case.dtype as u64) << 32);
    let prefix = weight_bytes(case.dtype, case.w_off(), seed as u32 ^ 0xbad0);
    let rows = weight_bytes(case.dtype, case.n * case.k, seed as u32 ^ 0x5eed);
    (
        two_codes(case.m, case.k, seed),
        tensor_bytes(&prefix, &rows),
        decode_weight(case.dtype, &rows),
    )
}

/// What a planted fault changes in the kernel's arithmetic on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    /// The first code's sum joined at 256 second steps, not 254.
    WrongStep,
    /// The minimum taken on the first code's stored sum alone.
    MinWithoutRemainder,
    /// The second code's sum left out of the joint integer.
    NoSecondCode,
}

/// One output's block terms as the kernel forms them in f32: the scale over 254 as `da`, the
/// folded block sum as `sa`, the joint integers as `i`.
fn joint_terms(q: &Quantized, w: &[WBlock], fault: Fault) -> Vec<BlockTerm> {
    let step = 1.0 / QUANT_Q8_LO_DIV;
    let join = match fault {
        Fault::WrongStep => 256,
        _ => QUANT_Q8_LO_DIV as i32,
    };
    w.iter()
        .enumerate()
        .map(|(b, wb)| {
            let [i1, i2] = code_dots(q, b, wb);
            let da = q.dact[b];
            let rest = match fault {
                Fault::MinWithoutRemainder => 0.0,
                _ => da * q.slo[b] * step,
            };
            BlockTerm {
                da: da * step,
                sa: q.sact[b] + rest,
                s: wb.s,
                m: wb.m,
                i: [0, 1].map(|h| {
                    i1[h] * join
                        + if fault == Fault::NoSecondCode {
                            0
                        } else {
                            i2[h]
                        }
                }),
            }
        })
        .collect()
}

/// The integer dots of weight block `wb` with the first and the second codes of activation block
/// `b`, per 16-element half.
fn code_dots(q: &Quantized, b: usize, wb: &WBlock) -> [[i32; 2]; 2] {
    [&q.codes, &q.qlo].map(|codes| {
        [0, 1].map(|h| {
            (h * 16..(h + 1) * 16)
                .map(|e| i32::from(codes[b * BLOCK + e]) * i32::from(wb.q[e]))
                .sum()
        })
    })
}

/// One output's exact value and the magnitudes of its leaves summed (the module doc's leaves).
fn joint_exact_and_mag(q: &Quantized, w: &[WBlock], dtype: DType) -> (f64, f64) {
    let step = 1.0 / f64::from(QUANT_Q8_LO_DIV);
    let (mut want, mut mag) = (0f64, 0f64);
    for (b, wb) in w.iter().enumerate() {
        let [i1, i2] = code_dots(q, b, wb);
        let da = f64::from(q.dact[b]);
        let p =
            [0, 1].map(|h| da * f64::from(wb.s[h]) * (f64::from(i1[h]) + f64::from(i2[h]) * step));
        want += p[0] + p[1];
        mag += if halves(dtype) {
            p[0].abs() + p[1].abs()
        } else {
            (p[0] + p[1]).abs()
        };
        if has_min(dtype) {
            let (m, sa) = (f64::from(wb.m), f64::from(q.sact[b]));
            let rest = da * f64::from(q.slo[b]) * step;
            want -= m * (sa + rest);
            mag += m.abs() * (sa.abs() + rest.abs());
        }
    }
    (want, mag)
}

/// The order of the joint builds: their scaled leaves and minimum are added as the one-code tile's.
fn joint_order(dtype: DType) -> Int8Order {
    Int8Order {
        lanes: Lanes::Sequential,
        term: if halves(dtype) {
            Term::HalvesEachAdded
        } else {
            Term::ScaledThenMinusMin
        },
    }
}

/// [`Evaluated`] of `case` for activations `x` and the decoded weight `w`, its host values taken
/// with `fault` planted. `want` and `mag` never are.
fn joint_evaluate(case: &Int8Case, x: &[f32], w: &[WBlock], fault: Fault) -> Evaluated {
    let order = joint_order(case.dtype);
    let forms = candidates(order.term, has_min(case.dtype));
    let mut e = Evaluated {
        want: Vec::new(),
        mag: Vec::new(),
        host: Vec::new(),
        floors: forms.iter().map(|&(name, _)| (name, Vec::new())).collect(),
        bound_k: leaves(case.dtype, case.k) - 1 + JOINT_LEAF_ROUNDINGS,
    };
    for row in x.chunks(case.k) {
        let q = emulate::quantize(Q8_TWO_CODE, row).expect("the emulation has two codes");
        for wr in w.chunks(case.k / BLOCK) {
            let (want, mag) = joint_exact_and_mag(&q, wr, case.dtype);
            e.want.push(want);
            e.mag.push(mag);
            let terms = joint_terms(&q, wr, fault);
            for ((_, host), &(_, form)) in e.floors.iter_mut().zip(forms) {
                host.push(int8_dot_in_form(order.lanes, form, &terms));
            }
        }
    }
    e.host.clone_from(&e.floors[0].1);
    e
}

/// Why the device that ran `r` cannot reach `case`'s build, or `None` where it can.
fn joint_unreachable(case: &Int8Case, r: &Run) -> Option<String> {
    if let Some(why) = unreachable_reason(case.family, r) {
        return Some(why.to_owned());
    }
    let need = mmq_wide_shared_bytes(case.dtype, MmqWideTile::Tile128x64, Some(LoForm::Joint));
    (case.tune == JOINT_WIDE_TUNE && need > r.max_shared as usize).then(|| {
        format!(
            "the 128x64 tile needs {need} bytes of shared memory, the device has {}",
            r.max_shared
        )
    })
}

/// `r`'s output against the reference `e`, or why the run is not the one `case` expects.
fn joint_score(case: &Int8Case, r: &Run, e: &Evaluated) -> Result<Score, String> {
    let (prec, row) = check_dispatch(&r.tags, case.stem)?;
    if prec != crate::precision::int8(Q8_TWO_CODE) || !row.narrow.is_empty() {
        return Err(format!(
            "`{}` declares {prec:?} and stores {:?}, not two codes in and f32 out",
            case.stem, row.narrow
        ));
    }
    Ok(bound::score(&r.got, &e.want, &e.mag, e.bound_k, &|_| 0.0).with_floor(e.rms_of(&e.host)))
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn int8_mmq_joint_matches_its_emulation() {
    let id = CASE_IDS[0];
    let (mut ran, mut failures) = (Vec::new(), Vec::new());
    let (mut worst, mut worst_rms) = (0f64, 0f64);
    for case in joint_cases() {
        let (t, w_bytes, w) = inputs(&case);
        let Some(r) = run_linear(&case.linear(), &t.x, &w_bytes) else {
            infr_testkit::note_skip(&format_args!("{id}: no Vulkan device"));
            return;
        };
        if let Some(why) = joint_unreachable(&case, &r) {
            infr_testkit::note_skip(&format_args!("{id} `{}` on {}: {why}", case.stem, r.device));
            continue;
        }
        let e = joint_evaluate(&case, &t.x, &w, Fault::None);
        let (others, fail) = e.conforming();
        let verdict = joint_score(&case, &r, &e).and_then(|score| {
            worst = worst.max(score.worst_ratio);
            worst_rms = worst_rms.max(score.rms_over_floor());
            say!(
                "{id} {:<24} {:<42} {score}; {others}",
                case.label(),
                case.stem
            );
            score.verdict().and_then(|()| fail.map_or(Ok(()), Err))
        });
        if let Err(why) = verdict {
            failures.push(format!("{} `{}`: {why}", case.label(), case.stem));
        }
        if !ran.contains(&case.stem) {
            ran.push(case.stem);
        }
    }
    say!(
        "RAN {id}: {} of {} builds, worst ratio to the bound {worst:.4}, \
         worst RMS over its floor {worst_rms:.3}",
        ran.len(),
        STEMS.len() + WIDE_STEMS.len()
    );
    assert!(failures.is_empty(), "{id}:\n{}", failures.join("\n"));
}

/// The cases the planted faults alter: Q4_K, which has a minimum, on each tile.
fn planted_cases() -> [Int8Case; 2] {
    [STEMS[0].1, WIDE_STEMS[0].1].map(|stem| {
        joint_cases()
            .into_iter()
            .find(|c| c.stem == stem)
            .expect("the build has cases")
    })
}

/// `t`'s activations with every second code zero: what a kernel that loses the second code, its
/// share of the block sum included, computes from the real ones.
fn without_second_codes(t: &TwoCodes) -> Vec<f32> {
    t.first
        .iter()
        .enumerate()
        .map(|(i, &c1)| element(t.d[i / BLOCK], c1, 0))
        .collect()
}

/// `t`'s activations with the second codes of each row's first two blocks exchanged, their first
/// codes and scales left: what a kernel that reads the second code of the wrong block computes.
fn with_swapped_second_codes(t: &TwoCodes, k: usize) -> Vec<f32> {
    let mut x = t.x.clone();
    for (r, row) in x.chunks_mut(k).enumerate() {
        for (e, v) in row.iter_mut().enumerate().take(2 * BLOCK) {
            let (at, other) = (r * k + e, r * k + (e + BLOCK) % (2 * BLOCK));
            // The largest elements keep theirs, which hold the scale.
            if t.first[at].abs() < 127 && t.first[other].abs() < 127 {
                *v = element(t.d[at / BLOCK], t.first[at], t.second[other]);
            }
        }
    }
    x
}

/// The real kernels on activations altered as each fault alters what the GEMM reads: over the
/// bound of the unaltered reference, and inside that of the activations they ran on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_lost_or_swapped_second_code_exceeds_the_joint_bound() {
    for case in planted_cases() {
        let (t, w_bytes, w) = inputs(&case);
        let base = joint_evaluate(&case, &t.x, &w, Fault::None);
        for (what, x) in [
            ("lost second codes", without_second_codes(&t)),
            (
                "swapped second codes",
                with_swapped_second_codes(&t, case.k),
            ),
        ] {
            let Some(r) = run_linear(&case.linear(), &x, &w_bytes) else {
                infr_testkit::note_skip(&format_args!("the planted {what}: no Vulkan device"));
                return;
            };
            if let Some(why) = joint_unreachable(&case, &r) {
                infr_testkit::note_skip(&format_args!("the planted {what} on {}: {why}", r.device));
                continue;
            }
            let caught = joint_score(&case, &r, &base).unwrap();
            say!("planted {what}, `{}`: {caught}", case.stem);
            let err = caught
                .verdict()
                .expect_err("the planted fault must fail its case");
            assert!(err.contains("its bound"), "caught by the bound: {err}");
            joint_score(&case, &r, &joint_evaluate(&case, &x, &w, Fault::None))
                .unwrap()
                .verdict()
                .expect("the same output is right for the activations it ran on");
        }
    }
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The cases name every joint build there is, each once per shape, and the table's row for each
/// names this family and allows the two-code quantizer alone.
#[test]
fn the_joint_cases_expect_every_joint_build() {
    let mut expected: Vec<&str> = joint_cases().iter().map(|c| c.stem).collect();
    expected.sort_unstable();
    expected.dedup();
    let mut built: Vec<&str> = crate::precision_table::BUILT_STEMS
        .iter()
        .copied()
        .filter(|s| s.ends_with("_lo_joint"))
        .collect();
    built.sort_unstable();
    assert_eq!(expected, built);
    for stem in expected {
        let row = row_of(TABLE, stem).unwrap();
        assert_eq!(row.case, Some(CASE_IDS[0]), "`{stem}`'s row");
        assert_eq!(row.allowed, [crate::precision::int8(Q8_TWO_CODE)]);
    }
}

/// The two-code quantizer gives back the scales and both codes the activations were built from.
#[test]
fn the_two_code_activations_come_back_as_their_codes() {
    for case in joint_cases() {
        let (t, ..) = inputs(&case);
        for (r, row) in t.x.chunks(case.k).enumerate() {
            let q = emulate::quantize(Q8_TWO_CODE, row).unwrap();
            let (at, blocks) = (r * case.k, case.k / BLOCK);
            let label = case.label();
            assert_eq!(q.codes, t.first[at..at + case.k], "{label}: row {r}");
            assert_eq!(q.qlo, t.second[at..at + case.k], "{label}: row {r}");
            assert_eq!(
                q.dact,
                t.d[r * blocks..(r + 1) * blocks],
                "{label}: row {r}"
            );
        }
    }
}

/// The activation rows the host model scores of a case. Its arithmetic is the same for every row,
/// and the block of zeros is in the second; the GPU test scores all rows.
const HOST_ROWS: usize = 16;

/// On every case the modelled kernel is inside the bound in each enumerated form, and every form
/// within the RMS multiple of the floor; on the two planted cases each host fault is over it.
#[test]
fn the_joint_host_model_passes_and_its_planted_faults_do_not() {
    for case in joint_cases() {
        let (t, _, w) = inputs(&case);
        let e = joint_evaluate(&case, &t.x[..HOST_ROWS * case.k], &w, Fault::None);
        let label = format!("{} `{}`", case.label(), case.stem);
        for (form, host) in &e.floors {
            let s = bound::score(host, &e.want, &e.mag, e.bound_k, &|_| 0.0);
            assert!(s.worst_ratio <= 1.0, "{label}, {form}: {s}");
        }
        let (note, fail) = e.conforming();
        say!("{label}: {note}");
        assert!(fail.is_none(), "{label}: {}", fail.unwrap());
    }
    for case in planted_cases() {
        let (t, _, w) = inputs(&case);
        for fault in [
            Fault::WrongStep,
            Fault::MinWithoutRemainder,
            Fault::NoSecondCode,
        ] {
            let e = joint_evaluate(&case, &t.x[..HOST_ROWS * case.k], &w, fault);
            let s = bound::score(&e.host, &e.want, &e.mag, e.bound_k, &|_| 0.0);
            say!("host {fault:?}, `{}`: {s}", case.stem);
            assert!(s.worst_ratio > 1.0, "{fault:?}: {s}");
        }
    }
}
