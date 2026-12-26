//! Checks that need no GPU.

use super::activations::GELU_C;
use super::activations::GELU_K;
use super::activations::act_inputs;
use super::activations::act_reference;
use super::norms::NORM_EPS;
use super::norms::NORM_SHAPES;
use super::norms::NormCase;
use super::norms::NormKind;
use super::norms::norm_floors;
use super::norms::norm_inputs;
use super::norms::norm_reference;
use super::norms::silu_f32;
use super::norms::spec_exp_low;
use super::orders::SOFTMAX_INV_LINE;
use super::orders::SOFTMAX_OUT_LINE;
use super::planted::RSQRT_LINE;
use super::planted::SOFTMAX_SCALE_LINE;
use super::planted::SOFTMAX_SUM_LINE;
use super::planted::SS_LINE;
use super::planted::source_of;
use super::rope::EXACT_DIV_LINE;
use super::rope::ROPE_DIM;
use super::rope::ROPE_HD;
use super::rope::ROPE_NH;
use super::rope::ROPE_THETA;
use super::rope::RopeKind;
use super::rope::SINCOS_LINE;
use super::rope::rope_ranges;
use super::rope::rope_reference;
use super::rope::rope_x;
use super::softmax::SOFTMAX_SHAPES;
use super::softmax::argmax_reference;
use super::softmax::logits;
use super::softmax::softcap_reference;
use super::softmax::softmax_reference;
use super::softmax::softmax_x;
use super::*;

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

#[test]
fn every_elementwise_case_expects_built_stems_whose_rows_name_its_family() {
    let mut families = BTreeSet::new();
    for case in cases() {
        for stem in case.stems {
            assert!(
                crate::precision_table::BUILT_STEMS.contains(stem),
                "{}: `{stem}` is not a built stem",
                case.label
            );
        }
        row_for(case.family, case.stems).unwrap_or_else(|why| panic!("{}: {why}", case.label));
        families.insert(case.family);
    }
    assert_eq!(
        families,
        CASE_IDS.iter().copied().collect(),
        "every family has cases"
    );
}

/// The planted copies edit lines the shaders still have, exactly once each.
#[test]
fn the_planted_edits_find_their_lines() {
    for (stem, line) in [
        ("rmsnorm", RSQRT_LINE),
        ("rmsnorm", SS_LINE),
        ("softmax", SOFTMAX_SCALE_LINE),
        ("softmax", SOFTMAX_SUM_LINE),
        ("softmax", SOFTMAX_INV_LINE),
        ("softmax", SOFTMAX_OUT_LINE),
        ("rmsnorm_wide", RSQRT_LINE),
        ("rope", SINCOS_LINE),
        ("rope_ff", SINCOS_LINE),
        ("rope_ff", EXACT_DIV_LINE),
    ] {
        let (_, text) = source_of(stem);
        assert_eq!(text.matches(line).count(), 1, "{stem}: `{line}`");
    }
}

/// [`SAFE_TANH_MAX_ARG`] and GELU's constants are what the shaders write.
#[test]
fn the_softcap_clamp_is_the_shaders() {
    let tanh = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/safe_tanh.glsl"),
    )
    .expect("read safe_tanh.glsl");
    assert!(
        tanh.contains(&format!(
            "const float SAFE_TANH_MAX_ARG = {SAFE_TANH_MAX_ARG:.1};"
        )),
        "safe_tanh.glsl's clamp is not {SAFE_TANH_MAX_ARG}"
    );
    let (_, act) = source_of("gelu_mul");
    assert!(act.contains("0.7978845608028654 * (g + 0.044715 * g * g * g)"));
}

/// The bound's arithmetic on hand-worked steps: a correctly rounded op allows half an ulp, a
/// product carries its operands' errors, `inversesqrt` widens by its interval and two ulp, and a
/// sum adds `2·γ(n)` of its terms' magnitudes.
#[test]
fn the_bounded_steps_follow_the_spec() {
    assert_eq!(ulp32(1.0), 2f64.powi(-23));
    assert_eq!(ulp32(1.5), 2f64.powi(-23));
    assert_eq!(ulp32(2.0), 2f64.powi(-22));
    let one = Bounded::exact(1.0);
    assert_eq!(one.add(one).e, 0.5 * 2f64.powi(-22));
    let a = Bounded { v: 2.0, e: 0.25 };
    let b = Bounded { v: 3.0, e: 0.5 };
    let p = a.mul(b);
    assert_eq!(p.v, 6.0);
    assert_eq!(
        p.e,
        2.0 * 0.5 + 3.0 * 0.25 + 0.25 * 0.5 + 0.5 * ulp32(6.0 + 1.875)
    );
    let r = Bounded { v: 4.0, e: 0.0 }.rsqrt();
    assert_eq!(r.v, 0.5);
    assert_eq!(r.e, RSQRT_ULPS * ulp32(0.5));
    let s = Bounded::sum([one, one, one]);
    assert_eq!(s.v, 3.0);
    assert_eq!(s.e, bound::BOUND_FACTOR * bound::gamma(3) * 3.0);
    // tanh near zero: the inherited bound is absolute, a few exp ulps, not relative to tanh(x).
    let t = Bounded::exact(1e-6).tanh();
    assert!(t.e > 1e-7 && t.e < 1e-5, "{t:?}");
}

/// Each reference sits within its own bound of a plain f32 evaluation on the host, for every
/// family: a bound narrower than one f32 evaluation's error is a derivation slip, found here
/// without a GPU. (The floors check the same for the reducing families on every run.)
#[test]
fn a_host_f32_evaluation_sits_inside_each_bound() {
    let check = |what: &str, got: &[f32], want: &[Bounded]| {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let err = (f64::from(*g) - w.v).abs();
            assert!(err <= w.e, "{what} output {i}: {g} vs {} ± {}", w.v, w.e);
        }
    };
    let (gate, up) = act_inputs(0xac7);
    let silu32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| silu_f32(g, host_exp) * u)
        .collect();
    check(
        "silu",
        &silu32,
        &act_reference(Activation::Silu, None, &gate, &up),
    );
    let gelu32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| {
            let t =
                (GELU_K * (g + GELU_C * g * g * g)).clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG);
            0.5 * g * (1.0 + t.tanh()) * u
        })
        .collect();
    check(
        "gelu",
        &gelu32,
        &act_reference(Activation::Gelu, None, &gate, &up),
    );
    let relu2_32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| {
            let r = g.max(0.0);
            r * r * u
        })
        .collect();
    check(
        "relu2",
        &relu2_32,
        &act_reference(Activation::ReluSquared, None, &gate, &up),
    );
    let sigmoid32: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| u / (1.0 + (-g).exp()))
        .collect();
    check(
        "mul_sigmoid",
        &sigmoid32,
        &act_reference(Activation::Sigmoid, None, &gate, &up),
    );
    let x = logits(4096, 1);
    let cap32: Vec<f32> = x
        .iter()
        .map(|&v| {
            30.0 * (v / 30.0)
                .clamp(-SAFE_TANH_MAX_ARG, SAFE_TANH_MAX_ARG)
                .tanh()
        })
        .collect();
    check("softcap", &cap32, &softcap_reference(&x, 30.0));
    let x = rope_x(3);
    let pos0 = rope_ranges()[2].1;
    let freqs = infr_core::math::rope_freqs(ROPE_THETA, ROPE_DIM);
    let mut rope32 = x.clone();
    for (head, chunk) in x.chunks(ROPE_HD).enumerate() {
        let pos = pos0 + (head / ROPE_NH) as u32;
        for i in 0..ROPE_DIM / 2 {
            let (s, c) = infr_core::math::rope_sin_cos(pos as f32, freqs[i], None);
            let (a, b) = (chunk[2 * i], chunk[2 * i + 1]);
            rope32[head * ROPE_HD + 2 * i] = a * c - b * s;
            rope32[head * ROPE_HD + 2 * i + 1] = a * s + b * c;
        }
    }
    check(
        "rope",
        &rope32,
        &rope_reference(RopeKind::Norm, &x, pos0, None, ROPE_SINCOS_ABS),
    );
}

/// The argmax reference keeps the lowest index of a tie, ignores the sentinel and below, and
/// gives 0 for a row with nothing above it.
#[test]
fn the_argmax_reference_resolves_ties_as_the_shader_does() {
    assert_eq!(argmax_reference(&[1.0, 3.0, 3.0, 2.0], false), 1);
    assert_eq!(argmax_reference(&[1.0, 3.0, 3.0, 2.0], true), 2);
    assert_eq!(argmax_reference(&[-2e30, -1e30, -3e30], false), 0);
    assert_eq!(argmax_reference(&[-2e30, -5.0, -3e30], false), 1);
}

/// The RMS of a host evaluation against the reference, as a multiple of `u·mag`.
fn host_rms(stem: &str, host: &[f32], want: &[Bounded], mag: &[f64]) -> f64 {
    let row = row_of(TABLE, stem).expect("a row");
    score(row, host, want, mag, None).rms_ratio
}

/// Every RMS-judged norm case's enumerated forms ([`norm_forms`](super::norms::norm_forms)) keep
/// their host RMS within `RMS_MULTIPLE` times the adopted floor's on the case's own inputs
/// ([`super::super::moe::conforming_floors`], which `norm_matches_its_emulation` also applies).
/// Each form's moved outputs are printed: a form can equal the floor on a shape (`rmsnorm_nw` at
/// 128 wide gives each of its 256 threads at most one square, which an fma of it onto zero rounds as
/// the product does), so the test asserts only that the forms move outputs somewhere. Red if an
/// enumerated form would fail the RMS against the floor while correct. The squares' contractions
/// into `ss` are enumerated but ruled out by `precise`, and held all the same.
#[test]
fn every_enumerated_norm_form_stays_within_the_multiple_of_the_floor() {
    let (mut checked, mut moved) = (0, 0);
    for (kind, rows, dim) in NORM_SHAPES {
        if !kind.judges_rms() {
            continue;
        }
        let c = NormCase { kind, rows, dim };
        let inp = norm_inputs(&c, 0x0e5);
        let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
        let floors = norm_floors(&c, &inp, NORM_EPS);
        let figures = order_figures(&floor, &floors[1..]);
        moved += figures.iter().filter(|&&(_, d, _)| d > 0).count();
        let (note, fail) = conforming_floors(&floors, floors[0].0, &|h| {
            host_rms(kind.stems()[0], h, &want, &mag)
        });
        let figures: Vec<String> = figures
            .iter()
            .map(|(form, d, n)| format!("{form} {d}/{n}"))
            .collect();
        say!(
            "{kind:?} {rows}x{dim}: {note}; outputs moved off the floor: {}",
            figures.join(", ")
        );
        assert!(fail.is_none(), "{kind:?} {rows}x{dim}: {}", fail.unwrap());
        checked += 1;
    }
    assert!(checked > 0, "no norm case judges its RMS");
    assert!(moved > 0, "no enumerated form moved any output");
}

/// The RMS check is kept only where the output's error is the reduction's. For each norm and
/// softmax case, the host evaluation's RMS with the host's `exp`, and with an `exp` off by the
/// spec's whole allowance in one direction (`spec_exp`, the worst bias a conforming driver may
/// have): where the second exceeds [`bound::RMS_MULTIPLE`] times the first, a conforming device
/// with no other error could fail the RMS, so the case is exp-dominated and must be judged by the
/// bound alone. Red if a case judged by its RMS is exp-dominated, or one held by the bound alone
/// for that reason is not.
#[test]
fn the_rms_is_judged_only_where_a_conforming_exp_stays_under_it() {
    let dominated =
        |stem: &str, want: &[Bounded], mag: &[f64], floor: &dyn Fn(fn(f32) -> f32) -> Vec<f32>| {
            let host = host_rms(stem, &floor(host_exp), want, mag);
            let spec = host_rms(stem, &floor(spec_exp_high), want, mag).max(host_rms(
                stem,
                &floor(spec_exp_low),
                want,
                mag,
            ));
            say!("{stem}: RMS {host:.4} with the host's exp, {spec:.4} with the spec's worst bias");
            spec > bound::RMS_MULTIPLE * host
        };
    for (kind, rows, dim) in NORM_SHAPES {
        if kind == NormKind::RmsF16 {
            continue;
        }
        let c = NormCase { kind, rows, dim };
        let inp = norm_inputs(&c, 0x0e5);
        let (want, mag, _) = norm_reference(&c, &inp, NORM_EPS, host_exp);
        let exp_bound = dominated(kind.stems()[0], &want, &mag, &|e| {
            norm_reference(&c, &inp, NORM_EPS, e).2
        });
        assert_eq!(
            exp_bound,
            !kind.judges_rms(),
            "{kind:?} {rows}x{dim}: exp-dominated {exp_bound}, judged by its RMS {}",
            kind.judges_rms()
        );
    }
    for (rows, dim, scale, _) in SOFTMAX_SHAPES {
        let x = softmax_x(rows, dim);
        let (want, _) = softmax_reference(&x, dim, scale, host_exp);
        let mag = own_mag(&want);
        let exp_bound = dominated("softmax", &want, &mag, &|e| {
            softmax_reference(&x, dim, scale, e).1.host
        });
        assert!(
            exp_bound,
            "softmax {rows}x{dim}: held by the bound alone, but not exp-dominated"
        );
    }
}
