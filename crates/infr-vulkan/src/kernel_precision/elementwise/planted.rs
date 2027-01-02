//! Planted faults the families must catch.

use super::activations::ActKind;
use super::activations::act_inputs;
use super::activations::act_reference;
use super::activations::run_act;
use super::norms::NORM_EPS;
use super::norms::NORM_SHAPES;
use super::norms::NormCase;
use super::norms::NormKind;
use super::norms::norm_inputs;
use super::norms::norm_reference;
use super::norms::run_norm;
use super::rope::ROPE_DIM;
use super::rope::RopeKind;
use super::rope::rope_divisors;
use super::rope::rope_ranges;
use super::rope::rope_reference;
use super::rope::rope_x;
use super::rope::run_rope;
use super::softmax::SOFTMAX_SHAPES;
use super::softmax::argmax_inputs;
use super::softmax::argmax_reference;
use super::softmax::logits;
use super::softmax::run_argmax;
use super::softmax::run_softcap;
use super::softmax::run_softmax;
use super::softmax::softcap_reference;
use super::softmax::softmax_reference;
use super::softmax::softmax_x;
use super::*;
use crate::recorder::Recorder;

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// `got` against `want` under the row of `stem`, judged as the family judges it.
pub(super) fn judged(
    stem: &str,
    got: &[f32],
    want: &[Bounded],
    floor: Option<&[f32]>,
) -> (Score, bool) {
    let row = row_of(TABLE, stem).expect("a row");
    let s = score(row, got, want, &own_mag(want), floor);
    (s, floor.is_some())
}

/// The layernorm case the epsilon fault runs: its row 1 has a variance near `NORM_EPS`.
const PLANTED_LAYER: NormCase = NormCase {
    kind: NormKind::Layer,
    rows: 128,
    dim: 300,
};

/// A norm that adds the wrong epsilon (ten times too large, as a misread config key would) is
/// what the real kernel computes when the op's epsilon is that value. So the fault is the
/// layernorm run at `10·eps`, scored against the reference at `eps`; the same output passes
/// against the reference at the epsilon it ran with.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_norm_epsilon_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted wrong norm epsilon: no Vulkan device");
        return;
    };
    let c = PLANTED_LAYER;
    let inp = norm_inputs(&c, 0x0e5);
    let wrong = 10.0 * NORM_EPS;
    let got = run_norm(&be, &c, &inp, wrong);
    let row = row_of(TABLE, "layernorm").expect("a row");
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let caught = score(row, &got, &want, &mag, Some(&floor));
    let err = caught
        .verdict()
        .expect_err("an epsilon ten times too large must exceed the bound");
    say!(
        "planted wrong norm epsilon on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let (want, mag, floor) = norm_reference(&c, &inp, wrong, host_exp);
    score(row, &got, &want, &mag, Some(&floor))
        .verdict()
        .unwrap_or_else(|why| panic!("the same output against the epsilon it ran with: {why}"));
}

/// A rope that drops its frequency divisor computes exactly what the build without divisors
/// computes. So the fault is the plain `rope` run at a large position, scored against the
/// divisors' reference; the same output passes against the reference without them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_rope_divisor_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted dropped rope divisor: no Vulkan device");
        return;
    };
    let pos0 = rope_ranges()[1].1;
    let x = rope_x(0xd1f);
    let (got, grids) =
        crate::recorder::capture_test_grids(|| run_rope(&be, RopeKind::Norm, false, &x, pos0));
    assert!(grids.iter().all(|(k, _)| *k == "rope"), "{grids:?}");
    let ff = rope_divisors(ROPE_DIM / 2);
    let want = rope_reference(RopeKind::Ff, &x, pos0, Some(&ff), ROPE_SINCOS_ABS);
    let (caught, rms) = judged("rope", &got, &want, None);
    let err = verdict(&caught, rms).expect_err("a dropped divisor must exceed the bound");
    say!(
        "planted dropped rope divisor on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let own = rope_reference(RopeKind::Norm, &x, pos0, None, ROPE_SINCOS_ABS);
    let (clean, rms) = judged("rope", &got, &own, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output without divisors: {why}"));
}

/// A softmax that never multiplies by its scale computes the softmax at scale 1: the real kernel
/// at scale 1, scored against the reference at 0.7; it passes against the reference at 1.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_softmax_scale_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted dropped softmax scale: no Vulkan device");
        return;
    };
    let (dim, scale) = (1000, 0.7f32);
    let x: Vec<f32> = {
        let mut rng = Lcg::new(0x5ca1);
        (0..64 * dim)
            .map(|_| uniform(&mut rng, -30.0, 30.0))
            .collect()
    };
    let got = run_softmax(&be, &x, dim, 1.0, false);
    let (want, _) = softmax_reference(&x, dim, scale, host_exp);
    let (caught, rms) = judged("softmax", &got, &want, None);
    let err = verdict(&caught, rms).expect_err("an unscaled softmax must exceed the bound");
    say!(
        "planted dropped softmax scale on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let (want, _) = softmax_reference(&x, dim, 1.0, host_exp);
    let (clean, rms) = judged("softmax", &got, &want, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output at scale 1: {why}"));
}

/// A softcap of the wrong cap is the real kernel at that cap: run at 30, scored against 50.
/// And GELU in place of SiLU is the real GELU kernel scored against SiLU's reference. Each passes
/// against its own.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_softcap_and_activation_exceed_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted wrong softcap and activation: no Vulkan device");
        return;
    };
    let x = logits(4096, 0xcab);
    let got = run_softcap(&be, &x, 30.0);
    let (caught, rms) = judged("softcap", &got, &softcap_reference(&x, 50.0), None);
    let err = verdict(&caught, rms).expect_err("a cap of 30 must exceed the bound of 50");
    say!("planted wrong softcap on {}: {err}", device_of(&be));
    let (clean, rms) = judged("softcap", &got, &softcap_reference(&x, 30.0), None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output at its own cap: {why}"));

    let (gate, up) = act_inputs(0x6e1);
    let got = run_act(&be, ActKind::Gelu, &gate, &up);
    let silu_ref = act_reference(Activation::Silu, None, &gate, &up);
    let (caught, rms) = judged("gelu_mul", &got, &silu_ref, None);
    let err = verdict(&caught, rms).expect_err("GELU must exceed SiLU's bound");
    say!("planted GELU for SiLU on {}: {err}", device_of(&be));
    let own = act_reference(Activation::Gelu, None, &gate, &up);
    let (clean, rms) = judged("gelu_mul", &got, &own, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the same output as GELU: {why}"));
}

/// SiLU in place of squared ReLU (BitNet b1.58 run as `bitnet`) is the real SiLU kernel scored
/// against squared ReLU's reference; the squared-ReLU kernel passes against the same one. Both
/// the separate and the fused gate/up form.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_silu_for_squared_relu_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted SiLU for squared ReLU: no Vulkan device");
        return;
    };
    let (gate, up) = act_inputs(0x2e1);
    let want = act_reference(Activation::ReluSquared, None, &gate, &up);
    let run = |kind: ActKind| {
        let (got, grids) = crate::recorder::capture_test_grids(|| run_act(&be, kind, &gate, &up));
        let stem = kind.stems()[0];
        assert!(grids.iter().all(|(k, _)| *k == stem), "{grids:?}");
        assert!(!grids.is_empty(), "{stem} did not run");
        got
    };
    for (planted, real) in [
        (ActKind::Silu, ActKind::ReluSquared),
        (ActKind::SiluFused, ActKind::ReluSquaredFused),
    ] {
        let stem = real.stems()[0];
        let (caught, rms) = judged(stem, &run(planted), &want, None);
        let err = verdict(&caught, rms).expect_err("SiLU must exceed squared ReLU's bound");
        say!(
            "planted SiLU for squared ReLU ({stem}) on {}: {err}",
            device_of(&be)
        );
        let (clean, rms) = judged(stem, &run(real), &want, None);
        verdict(&clean, rms).unwrap_or_else(|why| panic!("{stem}: {why}"));
    }
}

/// The tie rule has teeth: on the rows whose maximum is planted three times, a reference that
/// keeps the highest index of a tie disagrees with the kernel, which keeps the lowest.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_argmax_tie_rule_disagrees_with_the_gpu() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted wrong argmax tie rule: no Vulkan device");
        return;
    };
    let (n, rows) = (151_936, 3);
    let x = argmax_inputs(n, rows);
    let got = run_argmax(&be, &x, n, rows);
    let lowest: Vec<u32> = x.chunks(n).map(|r| argmax_reference(r, false)).collect();
    let highest: Vec<u32> = x.chunks(n).map(|r| argmax_reference(r, true)).collect();
    say!(
        "argmax ties on {}: the kernel {got:?}, lowest {lowest:?}, highest {highest:?}",
        device_of(&be)
    );
    assert_eq!(got, lowest);
    assert!(
        got.iter().zip(&highest).all(|(g, h)| g != h),
        "the highest-index rule must miss every tie"
    );
}

/// The text of `stem`'s shader source, from the file the build script compiles it from.
pub(super) fn source_of(stem: &str) -> (&'static [&'static str], String) {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| panic!("no built stem {stem}"))
        .1;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(args.last().expect("a stem's arguments end with its source"));
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    (args, text)
}

/// `stem`'s shader with each `(from, to)` edit made where `from` occurs exactly once, compiled
/// with the build's arguments for the stem.
pub fn edited(stem: &str, edits: &[(&str, &str)]) -> Vec<u32> {
    let (args, mut text) = source_of(stem);
    for (from, to) in edits {
        assert_eq!(
            text.matches(from).count(),
            1,
            "`{from}` is not in {stem}'s source exactly once"
        );
        text = text.replacen(from, to, 1);
    }
    crate::shader_scan::compile_source(args, &text)
}

/// A built or edited `rmsnorm.comp` (its base build: `x`, `w`, `y`, push `rows, dim, eps`) over
/// `rows` rows of `x`.
pub(super) fn run_norm_spv(
    be: &VulkanBackend,
    name: &'static str,
    spv: &[u32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    eps: f32,
) -> Vec<f32> {
    let dim = w.len();
    let k = be.kernel_params(name, spv, 3, 12, Recorder::declared_params_of(be, spv));
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&eps.to_ne_bytes());
    be.run_kernel(k, &[x, w], rows * dim, &push, rows as u32)
        .expect("run the norm")
}

/// A built or edited `softmax.comp` (its push-constant build: `x`, `y`, push `rows, dim, scale`)
/// over rows of `dim`.
pub(super) fn run_softmax_spv(
    be: &VulkanBackend,
    name: &'static str,
    spv: &[u32],
    x: &[f32],
    dim: usize,
    scale: f32,
) -> Vec<f32> {
    let rows = x.len() / dim;
    let k = be.kernel_params(name, spv, 2, 12, Recorder::declared_params_of(be, spv));
    let mut push = [0u8; 12];
    push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
    push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
    push[8..12].copy_from_slice(&scale.to_ne_bytes());
    be.run_kernel(k, &[x], rows * dim, &push, rows as u32)
        .expect("run the softmax")
}

/// `rmsnorm.comp`'s f32 sum of squares, and the planted copy's, whose accumulator clears its low
/// 13 mantissa bits (keeping f16's ten) after every add. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
pub(super) const SS_LINE: &str = "{ float v = x[base + i]; ss += v * v; }";
const F16_SS_LINE: &str =
    "{ float v = x[base + i]; ss = uintBitsToFloat(floatBitsToUint(ss + v * v) & 0xFFFFE000u); }";

/// `softmax.comp`'s scale and row sum, and the planted copies': the scale and the row sum's
/// accumulator each with their low 13 mantissa bits cleared (f16's ten kept). Integer bitmask
/// truncation keeps the copy free of the f16 extensions, prevents drivers from eliding an
/// `unpackHalf2x16(packHalf2x16(…))` round-trip back to f32, and truncates deterministically
/// regardless of a driver's `packHalf2x16` rounding mode.
pub(super) const SOFTMAX_SCALE_LINE: &str = "float scale = pc.scale;";
const TRUNCATED_SCALE_LINE: &str =
    "float scale = uintBitsToFloat(floatBitsToUint(pc.scale) & 0xFFFFE000u);";
pub(super) const SOFTMAX_SUM_LINE: &str = "sum += exp(x[base + i] * scale - m0);";
const F16_SUM_LINE: &str =
    "sum = uintBitsToFloat(floatBitsToUint(sum + exp(x[base + i] * scale - m0)) & 0xFFFFE000u);";

/// A precision fault in a reduction: `rmsnorm.comp` with its sum of squares accumulated in f16,
/// built by `glslc` and scored as the norm family scores `rmsnorm`, on its 4096-wide case (16
/// terms a thread). Red unless the bound or the RMS catches it; the built kernel passes the same
/// check on the same inputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_sum_of_squares_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted f16 sum of squares: no Vulkan device");
        return;
    };
    let (kind, rows, dim) = NORM_SHAPES[1];
    assert_eq!(
        (kind, dim),
        (NormKind::Rms, 4096),
        "the 4096-wide rmsnorm case"
    );
    let c = NormCase { kind, rows, dim };
    let inp = norm_inputs(&c, 0x0e5);
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let row = row_of(TABLE, "rmsnorm").expect("a row");
    let copy = edited("rmsnorm", &[(SS_LINE, F16_SS_LINE)]);
    let got = run_norm_spv(
        &be,
        "rmsnorm_planted_f16_ss",
        &copy,
        &inp.x,
        &inp.w,
        rows,
        NORM_EPS,
    );
    let caught = score(row, &got, &want, &mag, Some(&floor));
    let err = caught
        .verdict()
        .expect_err("an f16 sum of squares must fail the norm's check");
    say!(
        "planted f16 sum of squares on {}, caught by {}: {err}",
        device_of(&be),
        caught_by(&caught)
    );
    let built = run_norm_spv(
        &be,
        "rmsnorm",
        crate::kernels::rmsnorm_spv(),
        &inp.x,
        &inp.w,
        rows,
        NORM_EPS,
    );
    score(row, &built, &want, &mag, Some(&floor))
        .verdict()
        .unwrap_or_else(|why| panic!("the built kernel on the same inputs: {why}"));
}

/// Precision faults in the softmax: `softmax.comp` with its scale cut to f16's mantissa, and
/// with its row sum accumulated in f16, each built by `glslc` and run on the 32768-wide case at
/// scale 0.7 (not a short mantissa, so the cut moves it; 128 terms a thread), and judged as the
/// family judges it: the bound, and the row sums ([`row_sum_score`]). Red unless the bound catches
/// each, and unless the row sums catch the f16 sum (the cut scale changes every weight but not
/// how they normalise, so its rows still sum to one); the built kernel passes both on the same
/// inputs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_narrow_softmax_exceeds_the_bound() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted narrow softmax: no Vulkan device");
        return;
    };
    let (rows, dim, scale, dynamic) = SOFTMAX_SHAPES[1];
    assert_eq!(
        (dim, scale, dynamic),
        (32_768, 0.7, false),
        "the 32768-wide softmax case"
    );
    let x = softmax_x(rows, dim);
    let (want, sums) = softmax_reference(&x, dim, scale, host_exp);
    let truncated = edited("softmax", &[(SOFTMAX_SCALE_LINE, TRUNCATED_SCALE_LINE)]);
    let f16_sum = edited("softmax", &[(SOFTMAX_SUM_LINE, F16_SUM_LINE)]);
    for (name, spv, what, by_sums) in [
        (
            "softmax_planted_truncated_scale",
            &truncated,
            "scale cut to f16's mantissa",
            false,
        ),
        ("softmax_planted_f16_sum", &f16_sum, "f16 row sum", true),
    ] {
        let got = run_softmax_spv(&be, name, spv, &x, dim, scale);
        let (caught, rms) = judged("softmax", &got, &want, None);
        let err = verdict(&caught, rms).expect_err("a narrow softmax step must exceed the bound");
        let rs = row_sum_score(&got, &sums);
        say!(
            "planted {what} on {}, caught by the worst-case bound: {err}; {rs}, {:.1}x its limit",
            device_of(&be),
            rs.rms / rs.limit()
        );
        if by_sums {
            rs.verdict()
                .expect_err("an f16 row sum must fail the row-sum check");
        }
    }
    let built = run_softmax_spv(
        &be,
        "softmax",
        crate::kernels::softmax_spv(),
        &x,
        dim,
        scale,
    );
    let (clean, rms) = judged("softmax", &built, &want, None);
    verdict(&clean, rms).unwrap_or_else(|why| panic!("the built kernel on the same inputs: {why}"));
    let rs = row_sum_score(&built, &sums);
    say!("the built softmax on the same inputs: {rs}");
    rs.verdict()
        .unwrap_or_else(|why| panic!("the built kernel's row sums: {why}"));
}

/// `rmsnorm.comp`'s scale line, and the planted copy's.
pub(super) const RSQRT_LINE: &str = "float scale = inversesqrt(ms);";
const ONE_OVER_SQRT_LINE: &str = "float scale = 1.0 / sqrt(ms);";
/// The same copy with the scale `precise`, so the compiler may not fold the reciprocal of the
/// root back into one `inversesqrt`.
const PRECISE_ONE_OVER_SQRT_LINE: &str = "precise float scale = 1.0 / sqrt(ms);";

/// Rows whose every step before the scale is exact, so a row's output 1 is the kernel's
/// `inversesqrt` of a known argument: small integers (each square, and the row's sum of squares,
/// exact in f32), a 1 at element 1 so its output is the scale itself, a weight of ones, a
/// power-of-two width (the mean square is the exact quotient) and no epsilon.
fn scale_probe_rows(rows: usize, dim: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x5c41e);
    let mut x: Vec<f32> = (0..rows * dim)
        .map(|_| (rng.bits() % 61) as f32 - 30.0)
        .collect();
    for row in x.chunks_mut(dim) {
        row[1] = 1.0;
    }
    x
}

/// How far each probe row's scale (its output 1) lies from the exact reciprocal root of its
/// exact mean square: the most ulps any row reaches, and the most of its spec bound (the
/// quotient's [`DIV_ULPS`] and `inversesqrt`'s [`RSQRT_ULPS`], [`Bounded`]) any row uses.
fn worst_scale(x: &[f32], got: &[f32], dim: usize) -> (f64, f64) {
    assert_eq!(got.len(), x.len(), "output values for input values");
    x.chunks(dim)
        .zip(got.chunks(dim))
        .map(|(row, out)| {
            let ss: f32 = row.iter().map(|&v| v * v).sum();
            let want = Bounded::exact(ss).div(Bounded::exact(dim as f32)).rsqrt();
            let err = (f64::from(out[1]) - want.v).abs();
            (err / ulp32(want.v), err / want.e)
        })
        .fold((0.0, 0.0), |(u, r), (eu, er)| {
            (
                infr_testkit::nan_max64(u, eu),
                infr_testkit::nan_max64(r, er),
            )
        })
}

#[test]
#[should_panic(expected = "output values for input values")]
fn a_short_output_is_not_scored_by_the_scale_bound() {
    worst_scale(&[1.0; 4], &[0.0, 1.0], 2);
}

#[test]
fn a_nan_scale_is_not_within_the_bound() {
    // Two rows of two: the first row's scale is NaN, the second's is exact.
    let x = [1.0f32; 4];
    let got = [0.0, f32::NAN, 0.0, 1.0];
    let (ulps, ratio) = worst_scale(&x, &got, 2);
    assert!(ulps.is_nan() && ratio.is_nan(), "ulps={ulps} ratio={ratio}");
}

/// A planted fault: `inversesqrt` replaced by `1/sqrt` in a copy of `rmsnorm.comp`,
/// built by `glslc` with the stem's build arguments and run beside the built kernel on the same
/// inputs, once as written and once with the scale `precise` (a compiler may otherwise fold
/// `1.0 / sqrt(x)` back into the same reciprocal-root instruction, and then the copy is the
/// built kernel in all but its SPIR-V). MEASUREMENT, not a gate: the copy's `sqrt` inherits
/// `1/inversesqrt` and its `/` adds [`DIV_ULPS`] more, so the spec lets it land several ulp off,
/// and a scale past `inversesqrt`'s own [`RSQRT_ULPS`] can still sit inside the family's bound,
/// which also allows the quotient `tot / dim` its [`DIV_ULPS`]. A gate on it would fail a
/// conforming driver whose `sqrt` and `/` are correctly rounded, which gives the copy no visible
/// error. It prints how many outputs each copy moved, each kernel's worst ratio to the norm
/// family's bound, and each kernel's scale on rows where nothing before the scale rounds
/// ([`scale_probe_rows`]), in ulps of the exact reciprocal root and as a fraction of the bound
/// for the built kernel's formula (the quotient's [`DIV_ULPS`], then [`RSQRT_ULPS`]).
///
/// What it asserts: the copy is not the built kernel (its SPIR-V differs), and the built kernel's
/// scale stays within its bound on the probe rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_rsqrt_as_one_over_sqrt_is_measured() {
    let Some(be) = backend(&[]) else {
        infr_testkit::note_skip(&"the planted 1/sqrt: no Vulkan device");
        return;
    };
    let copy = edited("rmsnorm", &[(RSQRT_LINE, ONE_OVER_SQRT_LINE)]);
    let precise = edited("rmsnorm", &[(RSQRT_LINE, PRECISE_ONE_OVER_SQRT_LINE)]);
    let built = crate::kernels::rmsnorm_spv();
    for spv in [&copy, &precise] {
        assert_ne!(
            spv.as_slice(),
            built,
            "the edit changed nothing in the SPIR-V"
        );
    }
    let kernels = [
        ("rmsnorm", built),
        ("rmsnorm_planted_sqrt", copy.as_slice()),
        ("rmsnorm_planted_sqrt_precise", precise.as_slice()),
    ];
    // The family's own case, through both kernels.
    let c = NormCase {
        kind: NormKind::Rms,
        rows: 128,
        dim: 300,
    };
    let inp = norm_inputs(&c, 0x0e5);
    let (want, mag, floor) = norm_reference(&c, &inp, NORM_EPS, host_exp);
    let row = row_of(TABLE, "rmsnorm").expect("a row");
    let mut outputs = Vec::new();
    for (name, spv) in kernels {
        let got = run_norm_spv(&be, name, spv, &inp.x, &inp.w, c.rows, NORM_EPS);
        let s = score(row, &got, &want, &mag, Some(&floor));
        say!(
            "{name} on {}: {} ({s})",
            device_of(&be),
            match s.verdict() {
                Ok(()) => "passes".to_string(),
                Err(_) => format!("caught by {}", caught_by(&s)),
            }
        );
        outputs.push(got);
    }
    for ((name, _), out) in kernels.iter().zip(&outputs).skip(1) {
        let moved = outputs[0]
            .iter()
            .zip(out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        say!("{name} moved {moved} of {} outputs", out.len());
    }
    // The scale alone, on rows where nothing before it rounds.
    let (rows, dim) = (8192, 256);
    let x = scale_probe_rows(rows, dim);
    let ones = vec![1.0f32; dim];
    let mut ratios = Vec::new();
    for (name, spv) in kernels {
        let got = run_norm_spv(&be, name, spv, &x, &ones, rows, 0.0);
        let (ulps, ratio) = worst_scale(&x, &got, dim);
        say!(
            "{name} scale over {rows} exact arguments on {}: worst {ulps:.3} ulp of the exact \
             root, {ratio:.4} of the bound",
            device_of(&be)
        );
        ratios.push(ratio);
    }
    assert!(
        ratios[0] <= 1.0,
        "the built kernel's scale is {}x its bound",
        ratios[0]
    );
}
