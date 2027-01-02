//! The 8x8x16 float prefill GEMM (`native_gemm_warp_f16.comp`'s `-DCM8` builds, `gemm.float_cm8`):
//! an F16 or BF16 weight on a device whose cooperative-matrix tile for it is 8x8x16.
//!
//! The reference is the exact sum over the operands its descriptor rounds to nearest (both f16 or
//! both bf16), so a build that cuts an activation's low bits off, or rounds it another way, is
//! outside the bound. The bound, `2·γ(k)·Σ|t_i|`, holds for any order of the additions. The floor
//! is the matrix unit's own accumulate on Xe1 ([`Order::CoopmatXe1`]), and a sequential sum on any
//! other unit, where this tile is not modelled ([`CoopmatUnit`]).
//!
//! Each dtype has two builds. The `_wr` one stages its operands in wide reads and takes a `k` that
//! is a multiple of 8 on a weight starting at an even element; the plain one takes the rest. They
//! round the activations in different code, so both are held to the reference on every kind of
//! shape: whole tiles, ragged rows and columns, a ragged `k`, and a weight with elements ahead of
//! it (BF16 only: an F16 Linear has no weight offset).

use super::xe1_order::{Compared, compare_with_the_model};
use super::*;
use std::fmt;

/// The case id of this family.
pub(super) const CASE_IDS: [&str; 1] = ["float_gemm_cm8"];

/// The float cases' pins ([`NO_KQ_FMA`]) with the 8x8x16 float tile on at every grid size.
const FLOAT_CM8: &[(&str, &str)] = &[
    ("gemv.kq_fma", "false"),
    ("gemv.bf16_dot", "false"),
    ("gemv.subgroup_rotate", "false"),
    ("gemv.coopvec", "false"),
    ("gemv.f16_rows", "1"),
    ("gemm.float_coopmat", "true"),
    ("gemm.float_cm8", "true"),
    ("gemm.float_cm8_min_grid", "0"),
];

/// `m` rows over the `n × k` weight of `dtype` that starts at element `w_off` of its tensor.
#[derive(Clone, Copy)]
struct Cm8Case {
    dtype: DType,
    m: usize,
    k: usize,
    n: usize,
    w_off: usize,
}

impl fmt::Display for Cm8Case {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            dtype,
            m,
            k,
            n,
            w_off,
        } = self;
        write!(f, "{dtype:?} m={m} k={k} n={n} w_off={w_off}")
    }
}

/// `(m, k, n)` of every case at the tensor's start.
const SHAPES: [(usize, usize, usize); 9] = [
    // Wide reads: whole tiles, a prefill chunk's rows, ragged rows and columns, and a last k step
    // only part full.
    (64, 512, 128),
    (512, 512, 128),
    (130, 512, 70),
    (64, LONG_K, 128),
    (33, 40, 70),
    // One element at a time: k past a multiple of 8, odd (every other weight row then starts at an
    // odd element), and shorter than one step.
    (64, 500, 128),
    (130, 509, 70),
    (64, LONG_K - 4, 128),
    (2, 13, 5),
];

/// `(m, k, n, w_off)` of the BF16 cases on a slice of a larger tensor. An odd offset takes the
/// one-element build whatever `k` is.
const OFFSET_SHAPES: [(usize, usize, usize, usize); 4] = [
    (33, 64, 70, 1),
    (64, 512, 128, 3),
    (33, 40, 70, 2),
    (33, 37, 70, 1),
];

fn cm8_cases() -> Vec<Cm8Case> {
    let mut out = Vec::new();
    for dtype in [DType::F16, DType::Bf16] {
        out.extend(SHAPES.map(|(m, k, n)| Cm8Case {
            dtype,
            m,
            k,
            n,
            w_off: 0,
        }));
    }
    out.extend(OFFSET_SHAPES.map(|(m, k, n, w_off)| Cm8Case {
        dtype: DType::Bf16,
        m,
        k,
        n,
        w_off,
    }));
    out
}

/// The build a case dispatches (`Recorder::matmul_float_cm8_at`).
fn cm8_stem(case: &Cm8Case) -> &'static str {
    let wide_reads = case.k.is_multiple_of(8) && case.w_off.is_multiple_of(2);
    match (case.dtype, wide_reads) {
        (DType::F16, false) => "native_gemm_warp_f16_cm8_sg8",
        (DType::F16, true) => "native_gemm_warp_f16_cm8_sg8_wr",
        (DType::Bf16, false) => "native_gemm_warp_bf16_cm8_sg8",
        (DType::Bf16, true) => "native_gemm_warp_bf16_cm8_sg8_wr",
        (dt, _) => panic!("no 8x8x16 float build over {dt:?} weights"),
    }
}

/// Seeded operands: activations and weights of four decades each, one large activation, and large
/// weights in the `w_off` elements ahead of the weight, so a kernel that starts at another element
/// is far off.
fn cm8_inputs(case: &Cm8Case) -> Inputs {
    let Cm8Case {
        dtype,
        m,
        k,
        n,
        w_off,
    } = *case;
    let mut rng = Lcg::new(0xc38 ^ (m * 131 + k * 7 + n) as u64 ^ (w_off as u64) << 32);
    let mut x: Vec<f32> = (0..m * k).map(|_| rng.value(false, X_DECADES)).collect();
    x[7] = 4096.0;
    let mut tensor = vec![2048.0; w_off];
    tensor.extend((0..n * k).map(|_| rng.value(false, W_DECADES)));
    let (tensor, w_bytes) = pack_weight(dtype, &tensor);
    Inputs {
        x,
        w: tensor[w_off..].to_vec(),
        w_bytes,
    }
}

/// `case` on the activations `x` and the weight tensor's bytes, or `None` where no device opens.
fn run_cm8(case: &Cm8Case, x: &[f32], w_bytes: &[u8]) -> Option<Run> {
    let op = LinearRun {
        dtype: case.dtype,
        m: case.m,
        k: case.k,
        n: case.n,
        w_off: case.w_off,
        no_coopmat: false,
        tune: FLOAT_CM8,
    };
    run_linear(&op, x, w_bytes)
}

/// Whether the run's device has the 8x8x16 tile for `dtype` with the tile's switch on.
fn has_tile(run: &Run, dtype: DType) -> bool {
    match dtype {
        DType::F16 => run.float_cm8,
        _ => run.bf16_cm8,
    }
}

/// The run's output against the reference over `inp`, unjudged.
fn score_cm8(case: &Cm8Case, run: &Run, inp: &Inputs) -> Result<Score, String> {
    let shape = (case.m, case.k, case.n);
    let (prec, row) = check_dispatch(&run.tags, cm8_stem(case))?;
    let (want, mag) = reference_n(&prec, &inp.x, &inp.w, shape)?;
    let order = order_of(cm8_stem(case), run.unit, 1);
    let floor = host_floor_n(order, &prec, &inp.x, &inp.w, shape, &want, &mag)?;
    Ok(bound::score(&run.got, &want, &mag, case.k, &|v| slack(row, v)).with_floor(floor))
}

/// Every case on a device with the tile, each held to its bound. A dtype whose tile the device does
/// not have is printed as skipped.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemm_cm8_matches_its_emulation() {
    const ID: &str = CASE_IDS[0];
    let mut ran = 0;
    let mut device = String::new();
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for case in cm8_cases() {
        let inp = cm8_inputs(&case);
        let Some(r) = run_cm8(&case, &inp.x, &inp.w_bytes) else {
            assert_eq!(ran, 0, "{ID}: no device opened for `{case}`");
            infr_testkit::note_skip(&format_args!("{ID}: no Vulkan device"));
            return;
        };
        if !has_tile(&r, case.dtype) {
            infr_testkit::note_skip(&format_args!(
                "{ID} {case} on {}: no 8x8x16 tile for it",
                r.device
            ));
            continue;
        }
        ran += 1;
        device.clone_from(&r.device);
        let stem = cm8_stem(&case);
        let verdict = score_cm8(&case, &r, &inp).and_then(|score| {
            worst = worst.max(score.worst_ratio);
            worst_rms = worst_rms.max(score.rms_over_floor());
            say!("{ID} {case} {stem}: {score}");
            score.verdict()
        });
        if let Err(why) = verdict {
            failures.push(format!("{case} `{stem}`: {why}"));
        }
    }
    if ran > 0 {
        say!(
            "RAN {ID} on {device}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its floor {worst_rms:.3}"
        );
    }
    assert!(failures.is_empty(), "{ID}:\n{}", failures.join("\n"));
}

/// Three planted faults, on one shape of each build; none edits a shader. The run gets operands
/// that make the unmodified kernel return what the faulty one would: activations already cut to the
/// format's mantissa (the narrowing that rounds toward zero), activations without one k step, and a
/// weight one element further on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_float_cm8_fault_exceeds_the_bound() {
    let mut caught = 0;
    for dtype in [DType::F16, DType::Bf16] {
        for k in [512, 500] {
            let case = Cm8Case {
                dtype,
                m: 64,
                k,
                n: 128,
                w_off: 0,
            };
            let inp = cm8_inputs(&case);
            let keep = match dtype {
                DType::F16 => !0x1FFFu32,
                _ => !0xFFFFu32,
            };
            let cut: Vec<f32> = inp
                .x
                .iter()
                .map(|v| f32::from_bits(v.to_bits() & keep))
                .collect();
            let mut dropped = inp.x.clone();
            for row in dropped.chunks_mut(k) {
                row[32..64].fill(0.0);
            }
            let mut shifted = inp.w_bytes.clone();
            shifted.rotate_left(2);
            for (fault, x, w_bytes) in [
                ("activations cut, not rounded", &cut, &inp.w_bytes),
                ("a dropped k step", &dropped, &inp.w_bytes),
                ("the weight one element on", &inp.x, &shifted),
            ] {
                let Some(r) = run_cm8(&case, x, w_bytes) else {
                    infr_testkit::note_skip(&"the planted float 8x8x16 faults: no Vulkan device");
                    return;
                };
                if !has_tile(&r, dtype) {
                    infr_testkit::note_skip(&format_args!(
                        "the planted {fault}, {case}: no 8x8x16 tile for it"
                    ));
                    continue;
                }
                let score = score_cm8(&case, &r, &inp).unwrap_or_else(|why| panic!("{why}"));
                let why = score
                    .verdict()
                    .expect_err(&format!("{case}: {fault} must exceed the bound"));
                say!("planted {fault}, {case}, caught: {why}");
                caught += 1;
            }
        }
    }
    say!("RAN the planted float 8x8x16 faults: {caught} caught");
}

/// Every built `_cm8_sg8` stem has a case that dispatches it, and its row names
/// this family.
#[test]
fn every_float_cm8_build_has_a_case() {
    let ours =
        |stem: &str| stem.starts_with("native_gemm_") && stem.split('_').any(|part| part == "sg8");
    assert_built_stems_are_cased(ours, cm8_cases().iter().map(cm8_stem));
    for case in cm8_cases() {
        assert_eq!(family_of(cm8_stem(&case)), Ok(CASE_IDS[0]), "{case}");
    }
}

// ─── the order the matrix unit adds in ────────────────────────────────────────────────────────

/// Operands for the order test: activations `m × k`, weights `n × k`, both already rounded.
type Operands = (Vec<f32>, Vec<f32>);

/// The operand sets the unit's order is held on, by name. `fill` gives `len` values of a number of
/// decades around 1, with random signs.
fn order_operands(name: &str, case: &Cm8Case) -> Operands {
    let Cm8Case { dtype, m, k, n, .. } = *case;
    let mut rng = Lcg::new(0x7e57_0000 ^ (k * 31 + name.len()) as u64 ^ (dtype as u64) << 40);
    let mut fill = |len: usize, decades: f32| -> Vec<f32> {
        (0..len).map(|_| rng.value(false, decades)).collect()
    };
    let (mut x, mut w) = match name {
        "narrow" => (fill(m * k, 0.5), fill(n * k, 0.5)),
        "wide" => (fill(m * k, 7.0), fill(n * k, 7.0)),
        _ => (fill(m * k, 4.0), fill(n * k, 4.0)),
    };
    let half = k / 2;
    match name {
        // The second half takes the first back, but for one term in eight.
        "cancelling" => {
            for row in x.chunks_mut(k) {
                row.copy_within(..half, half);
            }
            for row in w.chunks_mut(k) {
                for i in 0..half {
                    row[half + i] = if i % 8 == 3 { row[i] } else { -row[i] };
                }
            }
        }
        // A sum far above what comes after it, and one far below.
        "large sum first" => x.chunks_mut(k).for_each(|row| {
            row[..16].iter_mut().for_each(|v| *v *= 512.0);
            row[16..].iter_mut().for_each(|v| *v /= 512.0);
        }),
        "small sum first" => x.chunks_mut(k).for_each(|row| {
            row[..k - 16].iter_mut().for_each(|v| *v /= 512.0);
            row[k - 16..].iter_mut().for_each(|v| *v *= 512.0);
        }),
        // Beside zeros, among them negative ones.
        "zeros" => {
            x.iter_mut().skip(1).step_by(3).for_each(|v| *v = 0.0);
            w.iter_mut().skip(2).step_by(5).for_each(|v| *v = -0.0);
        }
        // Operands under f16's least normal value; bf16 holds them as normal ones.
        "f16 subnormals" => {
            x.iter_mut().skip(1).step_by(2).for_each(|v| *v *= 2e-7);
            w.iter_mut().step_by(3).for_each(|v| *v *= 2e-7);
        }
        _ => {}
    }
    let round = match dtype {
        DType::F16 => Round::F16,
        _ => Round::Bf16,
    };
    x.iter_mut().for_each(|v| *v = emulate::round(round, *v));
    (x, pack_weight(dtype, &w).0)
}

/// The Xe1 matrix unit adds in [`Order::CoopmatXe1`], bit for bit: every output of eight rows, for
/// both builds of both types, on operands the rule was not fitted on (it was fitted on seeded ones
/// of four decades at K 16, 32, 64 and 512), among them the K of the cases with the longest sums.
/// Infinities, NaN and results under f32's least normal value are not covered.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_float_8x8x16_gemm_adds_in_the_xe1_order() {
    const ROWS: usize = 8;
    let sets = [
        ("other seed", 512),
        ("other seed", 500),
        ("narrow", 512),
        ("wide", 512),
        ("cancelling", 512),
        ("large sum first", 512),
        ("small sum first", 512),
        ("zeros", 512),
        ("f16 subnormals", 512),
        ("other seed", LONG_K),
        ("other seed", LONG_K - 4),
    ];
    let (mut ran, mut wrong) = (0, Vec::new());
    for dtype in [DType::F16, DType::Bf16] {
        for (name, k) in sets {
            let case = Cm8Case {
                dtype,
                m: 64,
                k,
                n: 128,
                w_off: 0,
            };
            let (x, w) = order_operands(name, &case);
            let Some(r) = run_cm8(&case, &x, &pack_weight(dtype, &w).1) else {
                infr_testkit::note_skip(&"the Xe1 unit's order: no Vulkan device");
                return;
            };
            if r.unit != CoopmatUnit::Xe1 || !has_tile(&r, dtype) {
                infr_testkit::note_skip(&format_args!(
                    "the Xe1 unit's order, {dtype:?}, on {}",
                    r.device
                ));
                break;
            }
            check_dispatch(&r.tags, cm8_stem(&case)).unwrap_or_else(|why| panic!("{why}"));
            let Compared {
                same,
                sequential,
                first,
            } = compare_with_the_model(&r, &x, &w, (ROWS, k, case.n));
            let of = ROWS * case.n;
            let line = format!("{dtype:?} k={k} {name}: {same} of {of} equal the model");
            say!("ORDER {line}, {sequential} a sequential sum; first other {first:?}");
            ran += 1;
            if same != of {
                wrong.push(line);
            }
        }
    }
    say!("RAN the Xe1 unit's order: {ran} sets");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
