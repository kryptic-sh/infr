//! What the driver's GLSL built-ins (`/`, `sqrt`, `inversesqrt`, `exp`, `log`, `tanh` through
//! `safe_tanh.glsl`) return against correctly rounded results, over the arguments infr's kernels
//! reach. A measurement: the figures are printed, per device, and how close they are to correct
//! rounding is not asserted. A bare built-in is held to Vulkan's bound, or to the test's own where
//! Vulkan states none that can fail: `tanh`'s absolute limit and `exp`'s rules at the two ends of
//! binary32 ([`cases`]).
//!
//! `INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --release --lib --run-ignored all -E
//! 'test(builtin_accuracy)' --test-threads 1 --no-capture`
//!
//! The probe (`builtin_accuracy_tests/probe.comp`) is compiled at run time with the flags
//! `silu_mul` is built with, so no shipped build holds it. The references are
//! [`host`]'s. Each expression is a pipeline of its own. What each test asserts: every input of
//! its domain was run and scored, every word was written, one value planted a step off is
//! reported, and, for a bare built-in, the error stays within [`Bound`].
//!
//! `docs/internals/math.md`, "On the GPU", says what is measured and what is left out.

/// See the module's `say!` in `kernel_precision.rs`: a harness line, read with `--no-capture`.
macro_rules! say {
    ($($arg:tt)*) => {
        // print-ok: test-harness diagnostics, reached only by `#[test]`s
        println!($($arg)*)
    };
}

/// What the probe XORs a result's bits with (`probe.comp`, `PROBE_PUT`): a NaN payload no
/// built-in returns for an input that is not itself a NaN.
const KEY: u32 = 0x7fd5_5aad;

// After `say!`, which `gpu` and `score` use.
mod cases;
mod gpu;
mod host;
mod score;

use cases::*;
use gpu::{Gpu, compile, position_defines, probe_source, sources};
use infr_core::math;
use rayon::prelude::*;
use score::{Outcome, plant, verdict};

// ─── the measurements ─────────────────────────────────────────────────────────────────────────

/// Run `case` over `ranges`, print it, and run its position build over values of them, `f`
/// being its expression in `a`.
fn measure_at_positions(
    gpu: &Gpu,
    case: &Case,
    ranges: &[Range],
    push: Push,
    f: &str,
) -> score::Outcome {
    let started = std::time::Instant::now();
    say!("[builtin {}] {}", case.name, gpu.device);
    let mut values = position_values(ranges, &[]);
    let (got, mut main) = gpu.over_bits(case, ranges, push, &values);
    got.print(case);
    // The worst inputs too, whose main results the tally holds.
    for w in [got.normal.worst, got.subnormal.worst]
        .into_iter()
        .flatten()
    {
        values.push(w.args[0]);
        main.push(w.got);
    }
    gpu.positions(&case.name, f, &values, &main, push);
    say!("  took {:.1} s", started.elapsed().as_secs_f64());
    got
}

/// Run one bare built-in over its domain and at every position.
fn measure(case: Case, ranges: &[Range], expected: u64, position_f: &str) {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    measure_at_positions(&gpu, &case, ranges, Push::default(), position_f).check(&case, expected);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_exp_is_measured_within_vulkans_bound() {
    // Every binary32 but the NaNs: 2^32 less the two signs' 2^23 - 1 of them.
    let expected = (1u64 << 32) - 2 * u64::from(MIN_NORMAL - 1);
    measure(exp_case(), &EXP_DOMAIN, expected, "exp(a)");
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_log_is_measured_within_vulkans_bound() {
    // A binade and its upper end.
    let expected = u64::from(MIN_NORMAL) + 1;
    measure(log_case(), &LOG_DOMAIN, expected, "log(a)");
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_sqrt_is_measured_within_vulkans_bound() {
    // Every positive finite value.
    let expected = u64::from(MAX_FINITE);
    measure(sqrt_case(), &ROOT_DOMAIN, expected, "sqrt(a)");
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_inversesqrt_is_measured_within_vulkans_bound() {
    let expected = u64::from(MAX_FINITE);
    measure(rsqrt_case(), &ROOT_DOMAIN, expected, "inversesqrt(a)");
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_safe_tanh_is_measured_within_the_tests_limit() {
    // 0 to 10.0 (0x41200000) with both signs.
    let expected = 2 * (0x4120_0000 + 1);
    measure(
        tanh_case(),
        &tanh_domain(),
        expected,
        "tanh(clamp(a, -10.0, 10.0))",
    );
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_divide_by_the_kernels_fixed_divisors_is_measured() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let ranges = numerator_domain();
    // Four binades of numerators.
    let expected = 4 * u64::from(MIN_NORMAL);
    let divisors = DIMS
        .iter()
        .map(|&dim| {
            let case = fixed_divisor_case(format!("x / float({dim})"), "float(pc.ip)", dim as f32);
            (case, Push { ip: dim, fp: 0.0 })
        })
        .chain(CAPS.iter().map(|&cap| {
            let case = fixed_divisor_case(format!("x / cap {cap}"), "pc.fp", cap);
            (case, Push { ip: 0, fp: cap })
        }));
    for (case, push) in divisors {
        // The position run at one width that is no power of two.
        let got = if push.ip == 640 {
            measure_at_positions(&gpu, &case, &ranges, push, "a / float(pc.ip)")
        } else {
            let started = std::time::Instant::now();
            say!("[builtin {}] {}", case.name, gpu.device);
            let (got, _) = gpu.over_bits(&case, &ranges, push, &[]);
            got.print(&case);
            say!("  took {:.1} s", started.elapsed().as_secs_f64());
            got
        };
        got.check(&case, expected);
    }
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_divide_of_two_free_arguments_is_measured_within_vulkans_bound() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    for (seed, (class, f)) in divide_classes().into_iter().enumerate() {
        let case = free_divide_case();
        say!("[builtin a / b, {class}] {}", gpu.device);
        let inputs = samples(seed as u64 + 100, SAMPLES, f);
        let got = gpu.over_samples(&case, &inputs, Push::default());
        got.print(&case);
        got.check(&case, SAMPLES as u64);
    }
    // 1.0 / x over every mantissa, in the numerators' four binades.
    let case = reciprocal_case();
    let got = measure_at_positions(&gpu, &case, &numerator_domain(), Push::default(), "1.0 / a");
    got.check(&case, 4 * u64::from(MIN_NORMAL));
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_composites_of_one_argument_are_measured() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    let ranges = composite_domain();
    // 19 binades, both signs.
    let expected = 2 * 19 * u64::from(MIN_NORMAL);
    for (case, push) in composites_of_one() {
        let started = std::time::Instant::now();
        say!("[builtin {}] {}", case.name, gpu.device);
        let (got, _) = gpu.over_bits(&case, &ranges, push, &[]);
        got.print(&case);
        say!("  took {:.1} s", started.elapsed().as_secs_f64());
        got.check(&case, expected);
    }
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_gpu_composites_of_several_arguments_are_measured() {
    let Some(gpu) = Gpu::open() else {
        return;
    };
    // By value: a case's inputs are freed with it, or with the last case that shares them.
    for s in composites_sampled(SAMPLES) {
        say!("[builtin {}] {}", s.case.name, gpu.device);
        let got = gpu.over_samples(&s.case, &s.inputs, s.push);
        got.print(&s.case);
        got.check(&s.case, s.fixed.unwrap_or(SAMPLES as u64));
    }
}

// ─── the host side, no GPU ────────────────────────────────────────────────────────────────────

/// What a GPU that rounded every expression of `case` correctly would write for `inputs`.
fn written(case: &Case, inputs: &[Args]) -> Vec<u32> {
    inputs
        .iter()
        .flat_map(|&a| std::iter::repeat_n((case.want)(a).to_bits() ^ KEY, case.exprs.len()))
        .collect()
}

/// `words` of `inputs`, scored as a run's first chunk.
fn scored(case: &Case, words: &[u32], inputs: &[Args]) -> score::Outcome {
    Outcome::new(case.candidates()).absorb(case, words, |i| inputs[i])
}

/// The message [`Outcome::check`] fails with, if it does.
fn failure(case: &Case, words: &[u32], inputs: &[Args], expected: u64) -> Option<String> {
    let got = scored(case, words, inputs);
    let run = std::panic::AssertUnwindSafe(|| got.check(case, expected));
    std::panic::catch_unwind(run).err().map(|e| {
        e.downcast_ref::<String>()
            .expect("a formatted message")
            .clone()
    })
}

#[test]
fn the_tally_reports_a_result_one_ulp_off() {
    let case = log_case();
    let inputs: Vec<Args> = (0..10_000)
        .map(|i| [f32::from_bits(0x3f80_0100 + i), 0.0, 0.0])
        .collect();
    let mut words = written(&case, &inputs);
    let clean = scored(&case, &words, &inputs);
    assert_eq!(clean.normal.bit_equal, 10_000);
    assert!(clean.normal.misses.iter().all(Option::is_none));
    // One word of the measured expression one step up, of the GPU candidate one step down.
    let per = case.exprs.len();
    let up = f32::from_bits(words[7 * per] ^ KEY).next_up();
    words[7 * per] = up.to_bits() ^ KEY;
    words[9 * per + 1] = f32::from_bits(words[9 * per + 1] ^ KEY)
        .next_down()
        .to_bits()
        ^ KEY;
    words[11 * per] = 0;
    let got = scored(&case, &words, &inputs);
    assert_eq!(got.normal.bit_equal, 9_998);
    assert_eq!(got.normal.bins, [0, 0, 0, 0, 1, 0, 0]);
    assert_eq!(got.normal.unwritten, 1);
    assert_eq!(got.normal.misses[0].map(|m| m.index), Some(7));
    let worst = got.normal.worst.expect("a worst error");
    assert_eq!(worst.index, 7);
    assert!((0.5..1.5).contains(&worst.error), "{}", worst.error);
    // Far enough off and the bound's share passes 1.
    words[7 * per] = (up + 1e-3).to_bits() ^ KEY;
    let far = scored(&case, &words, &inputs);
    assert!(far.normal.over.expect("a share").error > 1.0);
}

/// Each assertion of [`Outcome::check`], by its message.
#[test]
fn a_short_unwritten_or_out_of_bound_run_fails_the_check() {
    let case = log_case();
    let inputs: Vec<Args> = (0..100)
        .map(|i| [f32::from_bits(0x3fa0_0000 + i), 0.0, 0.0])
        .collect();
    let words = written(&case, &inputs);
    assert_eq!(failure(&case, &words, &inputs, 100), None);
    let short = failure(&case, &words, &inputs, 101).expect("a short run");
    assert!(short.contains("inputs run"), "{short}");
    let mut unwritten = words.clone();
    unwritten[0] = 0;
    let unwritten = failure(&case, &unwritten, &inputs, 100).expect("an unwritten result");
    assert!(unwritten.contains("results not written"), "{unwritten}");
    let mut wrong = words;
    wrong[0] = 1.0f32.to_bits() ^ KEY;
    let wrong = failure(&case, &wrong, &inputs, 100).expect("a result far off");
    assert!(wrong.contains("times the bound"), "{wrong}");
}

/// Whether `case` fails its bound where the GPU returns `got` for `args` (every expression).
fn out_of_bound(case: &Case, args: Args, got: f32) -> bool {
    let words = vec![got.to_bits() ^ KEY; case.exprs.len()];
    match failure(case, &words, &[args], 1) {
        Some(message) => {
            assert!(message.contains("times the bound"), "{message}");
            true
        }
        None => false,
    }
}

#[test]
fn exp_beyond_its_range_is_held_to_the_tests_rule() {
    let case = exp_case();
    let at = |x: f32| [x, 0.0, 0.0];
    for x in [89.0, 8_388_608.0, f32::INFINITY] {
        for ok in [f32::INFINITY, f32::MAX] {
            assert!(!out_of_bound(&case, at(x), ok), "exp({x}) = {ok}");
        }
        for wrong in [0.0, 1.0, f32::MAX.next_down(), f32::NAN] {
            assert!(out_of_bound(&case, at(x), wrong), "exp({x}) = {wrong}");
        }
    }
    for x in [-104.0, -8_388_608.0, f32::NEG_INFINITY] {
        for ok in [0.0, f32::from_bits(1), f32::MIN_POSITIVE] {
            assert!(!out_of_bound(&case, at(x), ok), "exp({x}) = {ok:e}");
        }
        for wrong in [
            f32::MIN_POSITIVE.next_up(),
            -f32::from_bits(1),
            1.0,
            f32::NAN,
        ] {
            assert!(out_of_bound(&case, at(x), wrong), "exp({x}) = {wrong:e}");
        }
    }
    assert!(out_of_bound(&case, at(1.0), f32::NAN));
}

/// Each end of `exp`'s range, from both sides: where the ulp allowance still reaches past it,
/// and where it no longer does.
#[test]
fn exp_next_to_its_ends_takes_the_allowance_or_the_range() {
    let case = exp_case();
    let out = |bits: u32, got: f32| out_of_bound(&case, [f32::from_bits(bits), 0.0, 0.0], got);
    let ulps_below_max = |n: u32| f32::from_bits(f32::MAX.to_bits() - n);
    // exp(x) is 4 steps of `MAX`'s spacing past 2^128: the allowance, about 180 ulp of 2^-23
    // relative, reaches finite values below `MAX`.
    for got in [
        f32::INFINITY,
        f32::MAX,
        ulps_below_max(1),
        ulps_below_max(300),
    ] {
        assert!(!out(0x42b1_7218, got), "just past the top: {got:e}");
    }
    for got in [ulps_below_max(400), 0.0, 1.0] {
        assert!(out(0x42b1_7218, got), "just past the top: {got:e}");
    }
    // The argument before: exp(x) is finite, and infinity is within the allowance.
    for got in [f32::INFINITY, f32::MAX] {
        assert!(!out(0x42b1_7217, got), "just under the top: {got:e}");
    }
    assert!(out(0x42b1_7217, ulps_below_max(400)));
    // exp(x) is 38, 102 and 166 ulp above 2^-126, inside the allowance of about 177.
    for bits in [0xc2ae_ac4f, 0xc2ae_ac4e, 0xc2ae_ac4d] {
        for got in [0.0, f32::from_bits(1), f32::MIN_POSITIVE] {
            assert!(!out(bits, got), "just above the smallest normal: {got:e}");
        }
        assert!(out(bits, -f32::from_bits(1)));
        assert!(out(bits, 1.0));
    }
    // 230 ulp above it: the allowance does not reach below the smallest normal.
    for got in [0.0, f32::MIN_POSITIVE] {
        assert!(out(0xc2ae_ac4c, got), "past the allowance: {got:e}");
    }
}

#[test]
fn an_error_that_is_no_number_fails_the_bound() {
    let mut case = log_case();
    // An unbounded error over an unbounded bound is NaN. The first input leaves a share of 0,
    // which a NaN one compared as a number would not replace.
    case.bound = Bound::Absolute(f64::INFINITY);
    let inputs = [[1.25, 0.0, 0.0], [1.5, 0.0, 0.0]];
    let mut words = written(&case, &inputs);
    let per = case.exprs.len();
    words[0] = math::ln(1.25).next_up().to_bits() ^ KEY;
    words[per] = f32::NAN.to_bits() ^ KEY;
    let message = failure(&case, &words, &inputs, 2).expect("a NaN result");
    assert!(message.contains("times the bound"), "{message}");
}

#[test]
fn a_fixed_divisors_quotient_is_held_to_its_bound() {
    let case = fixed_divisor_case("x / 640".into(), "float(pc.ip)", 640.0);
    let args = [1.5, 0.0, 0.0];
    let q = 1.5f32 / 640.0;
    assert!(!out_of_bound(&case, args, q.next_up()));
    assert!(out_of_bound(
        &case,
        args,
        q.next_up().next_up().next_up().next_up()
    ));
}

#[test]
fn a_candidate_that_missed_is_not_evaluated_again() {
    let calls = std::sync::atomic::AtomicU64::new(0);
    let mut case = log_case();
    case.host = vec![(
        "never equal",
        Box::new(|_: Args| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            -1.0
        }),
    )];
    let inputs: Vec<Args> = (0..100)
        .map(|i| [f32::from_bits(0x3fb0_0000 + i), 0.0, 0.0])
        .collect();
    let words = written(&case, &inputs);
    let first = scored(&case, &words, &inputs);
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    // Missed in the normal class alone: the subnormal one may still learn something.
    assert!(!first.missed(1));
    let both = first.absorb(&case, &words, |i| inputs[i]);
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(both.normal.misses[1].map(|m| m.index), Some(0));
    assert_eq!(both.inputs(), 200);
}

#[test]
fn a_zero_of_the_other_sign_is_counted_apart() {
    let calls = std::sync::atomic::AtomicU64::new(0);
    let mut case = log_case();
    // log(1) is +0: the host candidate returns -0.
    case.host = vec![(
        "the other zero",
        Box::new(|_: Args| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            -0.0
        }),
    )];
    // Enough for the run to be scored in more than one piece.
    let inputs: Vec<Args> = vec![[1.0, 0.0, 0.0]; 10_000];
    let mut words = written(&case, &inputs);
    let per = case.exprs.len();
    for input in words.chunks_mut(per) {
        input[1] = (-0.0f32).to_bits() ^ KEY;
    }
    let got = scored(&case, &words, &inputs).absorb(&case, &words, |i| inputs[i]);
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 20_000);
    for (k, side) in ["GPU", "host"].into_iter().enumerate() {
        let zeros = got.normal.zeros[k];
        assert!(got.normal.misses[k].is_none(), "{side}");
        assert_eq!(zeros.count, 20_000, "{side}");
        assert_eq!(zeros.first.map(|m| m.index), Some(0), "{side}");
        let line = verdict(side, "x", got.normal.misses[k], zeros);
        assert!(line.starts_with("equal in value on every input"), "{line}");
        assert!(
            line.contains("20000 differ by a zero's sign only"),
            "{line}"
        );
    }
    // A miss in value is still one.
    words[7 * per + 1] = 1.0f32.to_bits() ^ KEY;
    let got = scored(&case, &words, &inputs);
    let miss = got.normal.misses[0];
    assert_eq!(miss.map(|m| m.index), Some(7));
    let line = verdict("GPU", "x", miss, got.normal.zeros[0]);
    assert!(line.starts_with("equals on every input: no "), "{line}");
}

#[test]
fn a_result_of_one_zero_or_infinity_is_counted_apart() {
    let case = exp_case();
    let inputs: Vec<Args> = [0.0, -200.0, 200.0, 1.0, 2.0]
        .iter()
        .map(|&x| [x, 0.0, 0.0])
        .collect();
    let mut words = written(&case, &inputs);
    let per = case.exprs.len();
    let up = f32::from_bits(words[4 * per] ^ KEY).next_up();
    words[4 * per] = up.to_bits() ^ KEY;
    let got = scored(&case, &words, &inputs).normal;
    assert_eq!((got.inputs, got.bit_equal), (5, 4));
    assert_eq!((got.varying, got.varying_equal), (2, 1));
    // tanh saturates to -1 as it does to 1: neither counts.
    let case = tanh_case();
    let inputs: Vec<Args> = [20.0, -20.0, 0.5].iter().map(|&x| [x, 0.0, 0.0]).collect();
    let got = scored(&case, &written(&case, &inputs), &inputs).normal;
    assert_eq!((got.inputs, got.varying, got.varying_equal), (3, 1, 1));
}

/// Every case's builds, with whether their inputs come from buffers.
fn every_case<'a>() -> Vec<(Case<'a>, bool)> {
    let mut out: Vec<(Case, bool)> = vec![
        exp_case(),
        log_case(),
        sqrt_case(),
        rsqrt_case(),
        tanh_case(),
        reciprocal_case(),
        fixed_divisor_case("x / float".into(), "float(pc.ip)", 640.0),
        fixed_divisor_case("x / cap".into(), "pc.fp", CAPS[0]),
    ]
    .into_iter()
    .map(|c| (c, false))
    .collect();
    out.extend(composites_of_one().into_iter().map(|(c, _)| (c, false)));
    out.push((free_divide_case(), true));
    out.extend(composites_sampled(0).into_iter().map(|s| (s.case, true)));
    out
}

#[test]
fn no_expression_is_compiled_beside_another() {
    let mut composites = 0;
    for (case, from_buffers) in every_case() {
        let built = sources(&case, from_buffers);
        assert_eq!(built.len(), case.exprs.len(), "{}", case.name);
        for (source, (_, expr)) in built.iter().zip(&case.exprs) {
            let body: Vec<&str> = source
                .lines()
                .filter(|l| l.starts_with("#define PROBE_BODY "))
                .collect();
            assert_eq!(
                body,
                [format!("#define PROBE_BODY PROBE_PUT(i, ({expr}));")],
                "{}",
                case.name
            );
        }
        composites += u32::from(case.exprs[0].0 == "as written");
    }
    // One-argument, sampled, and a norm scale per width and epsilon.
    assert_eq!(
        composites as usize,
        5 + 6 + DIMS.len() + SMALL_EPS_DIMS.len()
    );
}

#[test]
fn the_planted_step_is_reported() {
    let case = log_case();
    let inputs: Vec<Args> = (0..100)
        .map(|i| [f32::from_bits(0x3f90_0000 + i), 0.0, 0.0])
        .collect();
    plant(&case, &written(&case, &inputs), |i| inputs[i]);
}

#[test]
fn every_reference_is_the_nearest_value() {
    let mut rng = rngr::Lcg64::new(7);
    for (class, f) in divide_classes() {
        for _ in 0..50_000 {
            let [a, b, _] = f(&mut rng);
            let q = a / b;
            assert!(host::is_nearest_quotient(a, b, q), "{class}: {a:e}/{b:e}");
            assert!(!host::is_nearest_quotient(a, b, q.next_up()));
            assert!(!host::is_nearest_quotient(a, b, q.next_down()));
        }
    }
    // Subnormal quotients, a tie to even among them: 3 · 2^-150 rounds to 2^-148.
    let tiny = f32::from_bits(3);
    assert_eq!((tiny / 2.0).to_bits(), 2);
    assert!(host::is_nearest_quotient(tiny, 2.0, tiny / 2.0));
    assert!(!host::is_nearest_quotient(tiny, 2.0, f32::from_bits(1)));
    // Both roots, over values of every magnitude, the subnormals and the two ends included.
    let ends = [1, 2, MIN_NORMAL - 1, MIN_NORMAL, MAX_FINITE];
    for bits in (1..MAX_FINITE).step_by(9973).chain(ends) {
        let x = f32::from_bits(bits);
        let (s, r) = (x.sqrt(), host::rsqrt(x));
        assert!(host::is_nearest_sqrt(x, s), "sqrt {x:e}");
        assert!(!host::is_nearest_sqrt(x, s.next_up()));
        assert!(!host::is_nearest_sqrt(x, s.next_down()));
        assert!(host::is_nearest_rsqrt(x, r), "rsqrt {x:e}");
        assert!(!host::is_nearest_rsqrt(x, r.next_up()));
        assert!(!host::is_nearest_rsqrt(x, r.next_down()));
    }
}

/// The proof of [`host::rsqrt`], and that rounding twice in binary32 is not it.
#[test]
fn rsqrt_is_correctly_rounded_on_every_input() {
    // Two binades: every other positive binary32 is one of these times a power of 4.
    let twice_missed = (1.0f32.to_bits()..4.0f32.to_bits())
        .into_par_iter()
        .map(|bits| {
            let x = f32::from_bits(bits);
            assert!(host::is_nearest_rsqrt(x, host::rsqrt(x)), "{x:e}");
            u64::from(!host::is_nearest_rsqrt(x, 1.0 / x.sqrt()))
        })
        .sum::<u64>();
    assert!(twice_missed > 0, "rounding twice never missed");
}

#[test]
fn the_near_midpoint_samples_are_next_to_midpoints() {
    let mut rng = rngr::Lcg64::new(3);
    let (mut below, mut above, mut signs) = (0, 0, [0; 4]);
    for _ in 0..10_000 {
        let [a, b, _] = near_midpoint(&mut rng);
        below += u32::from(a.abs() < b.abs());
        above += u32::from(a.abs() > b.abs());
        signs[usize::from(a < 0.0) + 2 * usize::from(b < 0.0)] += 1;
        let exact = f64::from(a) / f64::from(b);
        let q = a / b;
        let other = if f64::from(q) > exact {
            q.next_down()
        } else {
            q.next_up()
        };
        let midpoint = (f64::from(q) + f64::from(other)) / 2.0;
        let ulp = (f64::from(q) - f64::from(other)).abs();
        assert!(
            (exact - midpoint).abs() < ulp / f64::from(1 << 22),
            "{a}/{b}"
        );
    }
    assert!(below > 1000 && above > 1000, "a < b {below}, a > b {above}");
    assert!(signs.iter().all(|&n| n > 1000), "signs {signs:?}");
}

/// `e` and `ln 2` as the standard library rounds them to binary32, and `tanh 1` =
/// `(e² - 1) / (e² + 1)` = 0.76159415595576488812, rounded to binary32 with Python's `decimal`.
#[test]
fn the_transcendental_references_give_known_values() {
    assert_eq!(math::exp(1.0).to_bits(), std::f32::consts::E.to_bits());
    assert_eq!(math::ln(2.0).to_bits(), std::f32::consts::LN_2.to_bits());
    assert_eq!(math::tanh(1.0).to_bits(), 0x3f42_f7d6);
}

#[test]
fn the_domains_hold_the_values_the_measurements_expect() {
    assert_eq!(count(&EXP_DOMAIN), 4_278_190_082);
    assert_eq!(count(&LOG_DOMAIN), 8_388_609);
    assert_eq!(count(&ROOT_DOMAIN), 2_139_095_039);
    assert_eq!(count(&tanh_domain()), 2_185_232_386);
    assert_eq!(count(&composite_domain()), 318_767_104);
    assert_eq!(count(&numerator_domain()), 33_554_432);
    // The generators, on a few draws: the GPU test holds the full sets to `SAMPLES`.
    for s in composites_sampled(16) {
        assert_eq!(
            s.inputs.len() as u64,
            s.fixed.unwrap_or(16),
            "{}",
            s.case.name
        );
    }
}

#[test]
fn the_probe_shaders_compile() {
    let mut built = std::collections::BTreeSet::new();
    for (case, from_buffers) in every_case() {
        built.extend(sources(&case, from_buffers));
    }
    for f in [
        "exp(a)",
        "log(a)",
        "sqrt(a)",
        "inversesqrt(a)",
        "tanh(clamp(a, -10.0, 10.0))",
        "a / float(pc.ip)",
        "1.0 / a",
    ] {
        built.insert(probe_source(&position_defines(f)));
    }
    built.par_iter().for_each(|source| {
        assert!(!compile(source).is_empty());
    });
    say!("distinct probe builds: {}", built.len());
}
