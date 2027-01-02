//! What each public function of `infr_core::math` costs against what it replaced: std's `f32`
//! function, or the expression the call sites wrote before (the helpers' docs say which). One
//! case per public function, and per slice function one case per tier the CPU has. Print-only:
//! it asserts no speed, only that the two arms of every case agree on the case's inputs (within
//! the case's stated bound) before anything is timed, so a case wired to the wrong function
//! fails instead of being timed. Run it in release, on a quiet machine, under `gatr perf`:
//!
//!   cargo nextest run -p infr-core --release --run-ignored all --no-capture \
//!     -E 'test(=measure_math_against_std)'
//!
//! `INFR_MATH_BENCH_CPU_ELEMENTS` sets the inputs per case and `INFR_MATH_BENCH_CPU_REPS` the
//! timed reps of each arm. The two arms of a case alternate (A, B, A, B, ...) after one warm-up
//! each, so clock drift lands on both; the figure is the median over the reps, with the min and
//! the max beside it, in ns per call (per element for a slice function).
//!
//! Both arms run the same loop shape: every input and every result goes through
//! `std::hint::black_box`, so neither arm is folded away or hoisted, and the results are
//! stored. The time includes that loop; a call that costs a nanosecond or two is partly the
//! loop around it, for both arms alike.
//!
//! Not covered, and so not in the output: the internal helpers (`canon`, the `*_lane` and
//! `*_finish` functions, the double-double and table code), `Tier::supported`, `Tier::best`,
//! `Tier::parse`, `tier` and `slice_fns` (selection, not arithmetic), the slice functions at
//! the active tier (each is one of the per-tier rows), and `rope_sin_cos` without a divisor (it
//! is the divisor case minus one division).

use infr_core::math;
use std::time::Instant;

/// Inputs per case: large enough to time in microseconds, small enough to stay in L2.
const DEFAULT_ELEMENTS: usize = 1 << 16;
/// Timed reps of each arm; odd, so the median is a measured rep.
const DEFAULT_REPS: usize = 15;
/// `rope_dim` of the `rope_freqs` case, the width of a common head.
const ROPE_DIM: usize = 128;
/// The divisor of the `rope_sin_cos` case (a YaRN-style per-pair factor).
const ROPE_DIVISOR: f32 = 4.0;
/// The largest distance in binary32 steps the two arms of a transcendental case may be apart:
/// the platform libraries are a few steps off the correctly rounded result, the module's
/// functions are not (`docs/internals/math.md`, "What it guarantees").
const LIBM_ULPS: u32 = 4;
/// Absolute slack of `gelu_tanh`: its `1 + tanh(..)` cancels to a few steps of 1 for negative
/// inputs, where one step of either arm's `tanh` is a large relative change of the result.
const GELU_ABS: f32 = 1e-6;
/// The module's slice functions equal its scalar functions bit for bit (`slices_equal_scalars`),
/// so against the platform's loop they hold the scalar functions' bound.
const SLICE_ULPS: u32 = LIBM_ULPS;

/// An arm: reads the case's `xs` and `ys`, writes `width` results per input into `out` (in
/// place over a copy of `xs` for an in-place slice function).
type Arm = Box<dyn Fn(&[f32], &[f32], &mut [f32])>;

/// How far apart a case's two arms may be on its inputs.
#[derive(Clone, Copy, Debug)]
struct Bound {
    ulps: u32,
    abs: f32,
}

impl Bound {
    const fn ulps(ulps: u32) -> Self {
        Self { ulps, abs: 0.0 }
    }
}

struct Case {
    name: String,
    xs: Vec<f32>,
    /// A second input (empty when the function takes one).
    ys: Vec<f32>,
    /// Results per input.
    width: usize,
    /// The arms take their input from `out`, which the harness fills from `xs` before the clock
    /// starts (the slice functions are in place).
    in_place: bool,
    /// What the function replaced: the baseline.
    theirs: Arm,
    ours: Arm,
    bound: Bound,
}

/// `v`'s position on the line of binary32 values: adjacent floats are adjacent integers, and
/// `-0.0` and `0.0` are the same point.
fn line(v: f32) -> i64 {
    let b = i64::from(v.to_bits());
    if b & 0x8000_0000 != 0 {
        -(b & 0x7fff_ffff)
    } else {
        b
    }
}

/// Whether `a` and `b` are within `bound`: both NaN, or equal infinities, or finite and within
/// `bound.ulps` steps or `bound.abs`.
fn close(a: f32, b: f32, bound: Bound) -> bool {
    if a.is_nan() || b.is_nan() {
        return a.is_nan() && b.is_nan();
    }
    if a.is_infinite() || b.is_infinite() {
        return a == b;
    }
    (a - b).abs() <= bound.abs || line(a).abs_diff(line(b)) <= u64::from(bound.ulps)
}

impl Case {
    fn out_len(&self) -> usize {
        self.xs.len() * self.width
    }

    /// Run `arm` once over the case's inputs into `out`.
    fn run(&self, arm: &Arm, out: &mut [f32]) {
        if self.in_place {
            out.copy_from_slice(&self.xs);
        }
        arm(&self.xs, &self.ys, out);
    }

    /// The correctness check: both arms on every input, results within the bound. An error
    /// names the first input that is not.
    fn check(&self) -> Result<(), String> {
        let (mut a, mut b) = (vec![0.0; self.out_len()], vec![0.0; self.out_len()]);
        self.run(&self.ours, &mut a);
        self.run(&self.theirs, &mut b);
        for (i, (&ours, &theirs)) in a.iter().zip(&b).enumerate() {
            if !close(ours, theirs, self.bound) {
                let at = i / self.width;
                return Err(format!(
                    "{}: input {at} (x = {:e}, y = {:?}): the module gives {ours:e}, the baseline \
                     {theirs:e}, more than {:?} apart",
                    self.name,
                    self.xs[at],
                    self.ys.get(at),
                    self.bound
                ));
            }
        }
        Ok(())
    }

    /// One timed run of `arm`, in ns per input.
    fn time(&self, arm: &Arm, out: &mut [f32]) -> f64 {
        if self.in_place {
            out.copy_from_slice(&self.xs);
        }
        let t = Instant::now();
        arm(
            std::hint::black_box(&self.xs),
            std::hint::black_box(&self.ys),
            std::hint::black_box(&mut *out),
        );
        std::hint::black_box(&*out);
        t.elapsed().as_nanos() as f64 / self.xs.len() as f64
    }
}

/// `(median, min, max)` of `v`; the median of an even count is the mean of the middle two.
fn summarize(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    let median = if v.len() % 2 == 1 {
        v[mid]
    } else {
        (v[mid - 1] + v[mid]) / 2.0
    };
    (median, v[0], v[v.len() - 1])
}

/// A count knob: unset takes `default`; set, it is a number above 0 or the test fails.
fn knob(key: &str, value: Result<String, std::env::VarError>, default: usize) -> usize {
    value.map_or(default, |s| {
        s.parse::<usize>()
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or_else(|| panic!("{key}: expected a number above 0 (got {s:?})"))
    })
}

// ── inputs ───────────────────────────────────────────────────────────────────────────────────

/// `n` values evenly from `lo` towards `hi`.
fn lin(n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|i| lo + (hi - lo) * (i as f32 / n as f32))
        .collect()
}

/// `n` values spread over `lo..hi` in a fixed scrambled order (xorshift32, seeded).
fn scattered(n: usize, lo: f32, hi: f32, seed: u32) -> Vec<f32> {
    let mut rng = rngr::XorShift32::new(seed);
    (0..n)
        .map(|_| lo + (hi - lo) * (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32)
        .collect()
}

/// The RoPE angles of the existing bench: positions 0.. against `1e6^(-2p/128)`.
fn rope_angles(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i / 64) as f32 * 1_000_000f32.powf(-2.0 * (i % 64) as f32 / 128.0))
        .collect()
}

// ── arms ─────────────────────────────────────────────────────────────────────────────────────

/// `out[i] = f(xs[i])`.
fn unary(f: impl Fn(f32) -> f32 + 'static) -> Arm {
    Box::new(move |xs, _, out| {
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = std::hint::black_box(f(std::hint::black_box(x)));
        }
    })
}

/// `out[i] = f(xs[i], ys[i])`.
fn binary(f: impl Fn(f32, f32) -> f32 + 'static) -> Arm {
    Box::new(move |xs, ys, out| {
        for ((o, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
            *o = std::hint::black_box(f(std::hint::black_box(x), std::hint::black_box(y)));
        }
    })
}

/// `out[2i], out[2i + 1] = f(xs[i])`.
fn pair(f: impl Fn(f32) -> (f32, f32) + 'static) -> Arm {
    Box::new(move |xs, _, out| {
        for (o, &x) in out.as_chunks_mut::<2>().0.iter_mut().zip(xs) {
            let (a, b) = std::hint::black_box(f(std::hint::black_box(x)));
            o[0] = a;
            o[1] = b;
        }
    })
}

/// An in-place slice function over `out`.
fn in_place(f: impl Fn(&mut [f32]) + 'static) -> Arm {
    Box::new(move |_, _, out| f(std::hint::black_box(out)))
}

/// `rope_freqs(theta, ROPE_DIM)` for every `theta` in `xs`, `ROPE_DIM / 2` results each.
fn rope_freqs_arm(f: impl Fn(f32) -> Vec<f32> + 'static) -> Arm {
    Box::new(move |xs, _, out| {
        for (o, &theta) in out.as_chunks_mut::<{ ROPE_DIM / 2 }>().0.iter_mut().zip(xs) {
            o.copy_from_slice(&std::hint::black_box(f(std::hint::black_box(theta))));
        }
    })
}

/// The slice functions' baselines: a loop of the platform's function written as the call sites
/// did.
fn std_loop(f: impl Fn(f32) -> f32 + 'static) -> Arm {
    Box::new(move |_, _, out| {
        for x in std::hint::black_box(&mut *out) {
            *x = f(*x);
        }
    })
}

// ── the cases ────────────────────────────────────────────────────────────────────────────────

/// The expression the gated GELU wrote, with the platform's `tanh`.
fn std_gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// The expression the DeltaNet scan wrote, with the platform's `exp` and `ln_1p`.
fn std_softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn case(name: &str, xs: Vec<f32>, ys: Vec<f32>, ours: Arm, theirs: Arm, bound: Bound) -> Case {
    Case {
        name: name.to_string(),
        xs,
        ys,
        width: 1,
        in_place: false,
        theirs,
        ours,
        bound,
    }
}

/// One case per public function, and per slice function one per supported tier.
fn cases(n: usize) -> Vec<Case> {
    let libm = Bound::ulps(LIBM_ULPS);
    let act = lin(n, -6.0, 6.0);
    let rope = rope_angles(n);
    // `theta^(-2p/rope_dim)` as `rope_freqs` writes the exponent, for the thetas of common models.
    let thetas = [10_000.0f32, 500_000.0, 1_000_000.0];
    let rope_x: Vec<f32> = (0..n).map(|i| thetas[i % thetas.len()]).collect();
    let rope_y: Vec<f32> = (0..n)
        .map(|i| -2.0 * (i % (ROPE_DIM / 2)) as f32 / ROPE_DIM as f32)
        .collect();
    let mut v = vec![
        case(
            "exp (softmax, -20..0)",
            lin(n, -20.0, 0.0),
            vec![],
            unary(math::exp),
            unary(f32::exp),
            libm,
        ),
        case(
            "expm1 (-20..0)",
            lin(n, -20.0, 0.0),
            vec![],
            unary(math::expm1),
            unary(f32::exp_m1),
            libm,
        ),
        case(
            "ln (1e-6..4)",
            lin(n, 1e-6, 4.0),
            vec![],
            unary(math::ln),
            unary(f32::ln),
            libm,
        ),
        case(
            "ln_1p (-0.9..4)",
            lin(n, -0.9, 4.0),
            vec![],
            unary(math::ln_1p),
            unary(f32::ln_1p),
            libm,
        ),
        case(
            "tanh (-6..6)",
            act.clone(),
            vec![],
            unary(math::tanh),
            unary(f32::tanh),
            libm,
        ),
        case(
            "sin (RoPE angles)",
            rope.clone(),
            vec![],
            unary(math::sin),
            unary(f32::sin),
            libm,
        ),
        case(
            "cos (RoPE angles)",
            rope.clone(),
            vec![],
            unary(math::cos),
            unary(f32::cos),
            libm,
        ),
        // The baseline is two std calls on one argument; LLVM may fuse them into one `sincosf`
        // on glibc, which would make this ratio a comparison against the fused call.
        Case {
            width: 2,
            ..case(
                "sin_cos (RoPE angles; two calls)",
                rope.clone(),
                vec![],
                pair(math::sin_cos),
                pair(|x| (x.sin(), x.cos())),
                libm,
            )
        },
        case(
            "powf (RoPE theta^e)",
            rope_x,
            rope_y,
            binary(math::powf),
            binary(f32::powf),
            libm,
        ),
        case(
            "powf (0.01..100 ^ -8..8)",
            scattered(n, 0.01, 100.0, 0x9e37_79b9),
            scattered(n, -8.0, 8.0, 0x85eb_ca6b),
            binary(math::powf),
            binary(f32::powf),
            libm,
        ),
        case(
            "sigmoid (-6..6)",
            act.clone(),
            vec![],
            unary(math::sigmoid),
            unary(|x| 1.0 / (1.0 + (-x).exp())),
            libm,
        ),
        case(
            "silu (-6..6)",
            act.clone(),
            vec![],
            unary(math::silu),
            unary(|x| x / (1.0 + (-x).exp())),
            libm,
        ),
        case(
            "gelu_tanh (-6..6)",
            act.clone(),
            vec![],
            unary(math::gelu_tanh),
            unary(std_gelu_tanh),
            Bound {
                ulps: LIBM_ULPS,
                abs: GELU_ABS,
            },
        ),
        case(
            "softplus (-20..20)",
            lin(n, -20.0, 20.0),
            vec![],
            unary(math::softplus),
            unary(std_softplus),
            libm,
        ),
        case(
            "rope_sin_cos (pos, freq, divisor; two calls)",
            lin(n, 0.0, 4096.0),
            scattered(n, 1e-4, 1.0, 0xc2b2_ae35),
            Box::new(|xs: &[f32], ys: &[f32], out: &mut [f32]| {
                for ((o, &p), &f) in out.as_chunks_mut::<2>().0.iter_mut().zip(xs).zip(ys) {
                    let (s, c) = std::hint::black_box(math::rope_sin_cos(
                        std::hint::black_box(p),
                        std::hint::black_box(f),
                        Some(ROPE_DIVISOR),
                    ));
                    o[0] = s;
                    o[1] = c;
                }
            }),
            Box::new(|xs: &[f32], ys: &[f32], out: &mut [f32]| {
                for ((o, &p), &f) in out.as_chunks_mut::<2>().0.iter_mut().zip(xs).zip(ys) {
                    let a = std::hint::black_box(p) * std::hint::black_box(f) / ROPE_DIVISOR;
                    let (s, c) = std::hint::black_box((a.sin(), a.cos()));
                    o[0] = s;
                    o[1] = c;
                }
            }),
            libm,
        ),
        // One result row of `rope_freqs` per theta: the cost per call of the whole row.
        Case {
            width: ROPE_DIM / 2,
            ..case(
                "rope_freqs (theta, rope_dim 128; per row of 64)",
                (0..n.min(4096)).map(|i| thetas[i % thetas.len()]).collect(),
                vec![],
                rope_freqs_arm(|t| math::rope_freqs(t, ROPE_DIM)),
                rope_freqs_arm(|t| {
                    (0..ROPE_DIM / 2)
                        .map(|p| t.powf(-2.0 * p as f32 / ROPE_DIM as f32))
                        .collect()
                }),
                libm,
            )
        },
    ];
    // The slice functions, at every tier this CPU has, each against a loop of the platform's
    // function in the call sites' expression.
    for tier in math::Tier::ALL {
        let Some(f) = math::slice_fns(tier) else {
            continue;
        };
        let t = tier.name();
        let slice = |name: &str, xs: Vec<f32>, ours: Arm, theirs: Arm| Case {
            name: format!("{name} [{t}]"),
            in_place: true,
            ..case("", xs, vec![], ours, theirs, Bound::ulps(SLICE_ULPS))
        };
        v.push(slice(
            "exp_slice (-20..0)",
            lin(n, -20.0, 0.0),
            in_place(f.exp),
            std_loop(f32::exp),
        ));
        v.push(Case {
            name: format!("exp_slice_to (-20..0) [{t}]"),
            ..case(
                "",
                lin(n, -20.0, 0.0),
                vec![],
                Box::new(move |xs, _, out| (f.exp_to)(std::hint::black_box(xs), out)),
                Box::new(|xs, _, out| {
                    for (o, &x) in out.iter_mut().zip(std::hint::black_box(xs)) {
                        *o = x.exp();
                    }
                }),
                Bound::ulps(SLICE_ULPS),
            )
        });
        v.push(slice(
            "exp_sub_slice (-10..10, m = 3)",
            lin(n, -10.0, 10.0),
            in_place(move |x| (f.exp_sub)(x, 3.0)),
            std_loop(|x| (x - 3.0).exp()),
        ));
        v.push(slice(
            "tanh_slice (-6..6)",
            act.clone(),
            in_place(f.tanh),
            std_loop(f32::tanh),
        ));
        v.push(slice(
            "sigmoid_slice (-6..6)",
            act.clone(),
            in_place(f.sigmoid),
            std_loop(|x| 1.0 / (1.0 + (-x).exp())),
        ));
        v.push(slice(
            "silu_slice (-6..6)",
            act.clone(),
            in_place(f.silu),
            std_loop(|x| x / (1.0 + (-x).exp())),
        ));
        v.push(Case {
            bound: Bound {
                ulps: SLICE_ULPS,
                abs: GELU_ABS,
            },
            ..slice(
                "gelu_tanh_slice (-6..6)",
                act.clone(),
                in_place(f.gelu_tanh),
                std_loop(std_gelu_tanh),
            )
        });
    }
    v
}

// ── the environment ──────────────────────────────────────────────────────────────────────────

#[cfg(target_os = "linux")]
fn cpu_name() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("model name").map(str::to_owned))
        })
        .and_then(|l| l.split_once(':').map(|(_, v)| v.trim().to_owned()))
        .unwrap_or_else(|| "unknown".to_string())
}

#[cfg(target_os = "windows")]
fn cpu_name() -> String {
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string())
}

#[cfg(target_os = "macos")]
fn cpu_name() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".to_string(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_string(),
        )
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn cpu_name() -> String {
    "unknown".to_string()
}

/// The kernel release where the OS exposes it as a file (Linux); `None` elsewhere, where
/// `std::env::consts::OS` is all the record has.
fn kernel_release() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| s.trim().to_string())
}

/// The CPU features the build was compiled to assume. `target-cpu=native` cannot be read back
/// from the test binary; its effect is: a native build on a wide CPU lists `avx2` and more here,
/// a baseline `x86-64` build lists none (on aarch64, `neon` is part of the baseline).
fn compiled_features() -> String {
    let mut v = Vec::new();
    macro_rules! feature {
        ($($f:literal),*) => { $(if cfg!(target_feature = $f) { v.push($f); })* };
    }
    feature!(
        "sse4.2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512vl", "avx512bw", "neon",
        "dotprod"
    );
    if v.is_empty() {
        "none beyond the target's baseline".to_string()
    } else {
        v.join(" ")
    }
}

// ── the tests ────────────────────────────────────────────────────────────────────────────────

/// Public functions of `infr_core::math` the benchmark does not time, with the reason.
const NOT_TIMED: &[(&str, &str)] = &[
    ("slice_fns", "selects a tier's table; no arithmetic"),
    ("tier", "reports the active tier; no arithmetic"),
    ("erf", "Rust std has no f32::erf platform baseline"),
    ("gelu_erf", "Rust std has no f32::erf platform baseline"),
    (
        "gelu_erf_slice",
        "Rust std has no f32::erf platform baseline",
    ),
    (
        "ln_f64",
        "binary64 logprobs helper; the benchmark harness only times f32 functions",
    ),
];

/// The function a case times: the first word of its name.
fn function_of(case: &Case) -> &str {
    case.name.split(' ').next().unwrap_or_default()
}

/// `line` without leading attributes (`#[inline] pub fn f` is `pub fn f`).
fn without_attributes(mut line: &str) -> &str {
    while let Some(rest) = line.strip_prefix("#[") {
        line = rest
            .split_once(']')
            .map_or("", |(_, after)| after)
            .trim_start();
    }
    line
}

/// The name of the function an unindented `pub [const] [unsafe] [async] [extern "abi"] fn NAME`
/// line declares. `pub(crate)` and the like do not match: they are not exported.
fn declared_function(line: &str) -> Option<&str> {
    let mut rest = without_attributes(line).strip_prefix("pub ")?.trim_start();
    loop {
        rest = match rest.split_once(char::is_whitespace) {
            Some(("const" | "unsafe" | "async" | "extern", after)) => after.trim_start(),
            Some((abi, after)) if abi.starts_with('"') => after.trim_start(),
            _ => break,
        };
    }
    let name = rest.strip_prefix("fn ")?;
    let end = name.find(['(', '<']).unwrap_or(name.len());
    Some(name[..end].trim())
}

/// The function names a `pub use` statement (its text after `pub use `, up to the `;`)
/// exports: the last segment, or the `as` name; every item of a flat `{..}` group. A glob or a
/// nested group is an error, never a silently dropped name. Types and constants (upper-case)
/// are not functions and are left out.
fn exported_names(statement: &str) -> Result<Vec<String>, String> {
    if statement.contains('*') {
        return Err(format!(
            "`pub use {statement}` is a glob: list the names it exports instead"
        ));
    }
    let items: Vec<&str> = match statement.split_once('{') {
        Some((_, group)) => {
            let inner = group.rsplit_once('}').map_or(group, |(inner, _)| inner);
            if inner.contains(['{', '}']) || inner.contains("::") {
                return Err(format!(
                    "`pub use {statement}` is a nested group: split it into flat groups"
                ));
            }
            inner.split(',').collect()
        }
        None => vec![statement.rsplit("::").next().unwrap_or_default()],
    };
    Ok(items
        .into_iter()
        .map(|item| item.rsplit(" as ").next().unwrap_or_default().trim())
        .filter(|n| n.starts_with(|c: char| c.is_ascii_lowercase()) && *n != "self")
        .map(str::to_string)
        .collect())
}

/// The public functions one `math` source file declares: its unindented `pub fn`s, and, in
/// `src/math.rs` (`exports`), the functions its `pub use` statements export.
fn scan_public_functions(text: &str, exports: bool) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = text
        .lines()
        .filter_map(declared_function)
        .map(str::to_string)
        .collect();
    if exports {
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            let Some(first) = without_attributes(line).strip_prefix("pub use ") else {
                continue;
            };
            let mut statement = first.to_string();
            while !statement.contains(';') {
                statement.push(' ');
                statement.push_str(lines.next().ok_or("a `pub use` without a `;`")?.trim());
            }
            let statement = statement.split(';').next().unwrap_or_default();
            names.extend(exported_names(statement)?);
        }
    }
    Ok(names)
}

/// The names of `infr_core::math`'s public functions, read from `src/math.rs` and
/// `src/math/*.rs`.
fn public_functions() -> Vec<String> {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let root = src.join("math.rs");
    let children = std::fs::read_dir(src.join("math"))
        .expect("read src/math")
        .map(|entry| entry.expect("src/math entry").path());
    let mut names = Vec::new();
    for path in std::iter::once(root.clone()).chain(children) {
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read a math source file");
        let exports = path == root;
        match scan_public_functions(&text, exports) {
            Ok(found) => names.extend(found),
            Err(e) => panic!("{}: {e}", path.display()),
        }
    }
    names.sort();
    names.dedup();
    names
}

#[test]
fn the_scan_finds_functions_through_qualifiers_and_attributes() {
    let text = "pub fn a(x: f32) {}\n#[inline] pub fn b<T>() {}\npub const fn c() {}\n\
                pub unsafe extern \"C\" fn d() {}\n#[inline]\n#[must_use] pub async fn e() {}\n\
                pub(crate) fn hidden() {}\n    pub fn indented() {}\nfn private() {}\n\
                pub const X: f32 = 1.0;\npub struct S;\npub fnord;\n";
    assert_eq!(
        scan_public_functions(text, false).unwrap(),
        ["a", "b", "c", "d", "e"]
    );
}

#[test]
fn the_scan_reads_flat_groups_renames_and_skips_types() {
    let text = "pub use a::one;\npub use b::{\n    two, Three,\n    four as five,\n};\n\
                pub use c::six as seven;\npub use d::Type;\npub use e::{self, eight};\n\
                #[cfg(x)] pub use f::nine;\n";
    assert_eq!(
        scan_public_functions(text, true).unwrap(),
        ["one", "two", "five", "seven", "eight", "nine"]
    );
}

#[test]
fn a_glob_a_nested_group_and_a_missing_semicolon_fail_loudly() {
    for (text, why) in [
        ("pub use x::*;\n", "glob"),
        ("pub use a::{b, c::d};\n", "nested group"),
        ("pub use a::{b, c::{d, e}};\n", "nested group"),
        ("pub use a::{b,\n", "without a `;`"),
    ] {
        let e = scan_public_functions(text, true).expect_err(text);
        assert!(e.contains(why), "{text:?}: {e}");
    }
}

/// Every public function is timed by some case or listed in [`NOT_TIMED`] with a reason, so a
/// function added to the module without a case fails here.
///
/// The scan is textual and errs towards demanding: an unindented `pub fn` that `math.rs` does not
/// re-export, or one under `#[cfg]`, is demanded anyway. That fails loudly, and a `NOT_TIMED`
/// entry with the reason settles it.
#[test]
fn every_public_function_has_a_case_or_a_reason() {
    let public = public_functions();
    for anchor in ["exp", "powf", "slice_fns", "sigmoid", "rope_freqs"] {
        assert!(
            public.iter().any(|n| n == anchor),
            "the scan of the math sources missed `{anchor}`: found {public:?}"
        );
    }
    let cases = cases(1 << 8);
    for name in &public {
        let timed = cases.iter().any(|c| function_of(c) == name);
        let skipped = NOT_TIMED.iter().any(|(n, _)| n == name);
        assert!(
            timed != skipped,
            "`{name}`: {}",
            if timed {
                "has a case and is also in NOT_TIMED"
            } else {
                "has no case and is not in NOT_TIMED"
            }
        );
    }
    for (name, _) in NOT_TIMED {
        assert!(
            public.iter().any(|n| n == name),
            "NOT_TIMED names `{name}`, which is not a public function"
        );
    }
    for c in &cases {
        assert!(
            public.iter().any(|n| n == function_of(c)),
            "case `{}` times no public function",
            c.name
        );
    }
}

/// The check runs on the real cases, so a case wired to the wrong function fails here, in the
/// ordinary suite, as well as before the timing.
#[test]
fn every_case_agrees_with_its_baseline_on_its_inputs() {
    let cases = cases(DEFAULT_ELEMENTS);
    for c in &cases {
        if let Err(e) = c.check() {
            panic!("{e}");
        }
    }
}

#[test]
fn a_case_wired_to_the_wrong_function_is_refused() {
    let wrong = case(
        "cos wired as sin",
        rope_angles(1 << 12),
        vec![],
        unary(math::cos),
        unary(f32::sin),
        Bound::ulps(LIBM_ULPS),
    );
    let e = wrong.check().expect_err("the check let a miswired case by");
    assert!(e.contains("cos wired as sin"), "{e}");
}

#[test]
fn the_closeness_test_counts_steps_and_treats_nan_and_infinity_exactly() {
    let b = Bound::ulps(2);
    let one = 1.0f32;
    let step = |v: f32, k: u32| f32::from_bits(v.to_bits() + k);
    assert!(close(one, step(one, 2), b));
    assert!(!close(one, step(one, 3), b));
    assert!(close(-0.0, 0.0, Bound::ulps(0)));
    assert!(close(f32::NAN, f32::NAN, b));
    assert!(!close(f32::NAN, 1.0, b));
    assert!(close(f32::INFINITY, f32::INFINITY, b));
    assert!(!close(f32::INFINITY, f32::MAX, b));
    assert!(close(1e-9, -1e-9, Bound { ulps: 0, abs: 1e-6 }));
}

#[test]
fn the_median_is_the_middle_value() {
    assert_eq!(summarize(vec![3.0, 1.0, 2.0]), (2.0, 1.0, 3.0));
    assert_eq!(summarize(vec![4.0, 1.0, 3.0, 2.0]), (2.5, 1.0, 4.0));
}

/// A knob that is set but not a number above 0 is an error, not the default.
#[test]
#[should_panic(expected = "INFR_MATH_BENCH_CPU_REPS")]
fn a_zero_knob_is_refused() {
    knob("INFR_MATH_BENCH_CPU_REPS", Ok("0".to_string()), 9);
}

#[test]
fn an_unset_knob_takes_its_default() {
    assert_eq!(
        knob(
            "INFR_MATH_BENCH_CPU_REPS",
            Err(std::env::VarError::NotPresent),
            9
        ),
        9
    );
}

#[test]
#[ignore = "benchmark: run in release on a quiet machine, under `gatr perf`"]
fn measure_math_against_std() {
    if cfg!(debug_assertions) {
        panic!("a debug build measures nothing useful: run with --release");
    }
    let n = knob(
        "INFR_MATH_BENCH_CPU_ELEMENTS",
        std::env::var("INFR_MATH_BENCH_CPU_ELEMENTS"),
        DEFAULT_ELEMENTS,
    );
    let reps = knob(
        "INFR_MATH_BENCH_CPU_REPS",
        std::env::var("INFR_MATH_BENCH_CPU_REPS"),
        DEFAULT_REPS,
    );
    println!(
        "cpu: {} ({}), os: {}{}",
        cpu_name(),
        std::env::consts::ARCH,
        std::env::consts::OS,
        kernel_release().map_or_else(String::new, |k| format!(" (kernel {k})"))
    );
    println!(
        "build: release, compiled-in features: {}",
        compiled_features()
    );
    println!(
        "slice tiers: {}",
        math::Tier::ALL
            .iter()
            .filter(|&&t| math::slice_fns(t).is_some())
            .map(|t| t.name())
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "{n} inputs per case, {reps} timed reps per arm after one warm-up each, arms alternated; \
         ns per call (per element for a slice function), one thread"
    );

    let cases = cases(n);
    for c in &cases {
        if let Err(e) = c.check() {
            panic!("{e}");
        }
    }
    println!(
        "check: all {} cases agree with their baselines",
        cases.len()
    );

    println!(
        "{:<50} {:>9} {:>9} {:>9}  {:>9} {:>9} {:>9}  {:>7}",
        "case", "math med", "min", "max", "base med", "min", "max", "ratio"
    );
    for c in &cases {
        let mut out = vec![0.0f32; c.out_len()];
        c.time(&c.ours, &mut out);
        c.time(&c.theirs, &mut out);
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            ours.push(c.time(&c.ours, &mut out));
            theirs.push(c.time(&c.theirs, &mut out));
        }
        let (a, a_min, a_max) = summarize(ours);
        let (b, b_min, b_max) = summarize(theirs);
        println!(
            "{:<50} {a:>9.2} {a_min:>9.2} {a_max:>9.2}  {b:>9.2} {b_min:>9.2} {b_max:>9.2}  {:>7.2}",
            c.name,
            a / b
        );
    }
}
