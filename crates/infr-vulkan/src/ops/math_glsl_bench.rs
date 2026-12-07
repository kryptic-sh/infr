//! What `math.glsl` costs against the driver built-in each function replaces, through the chain
//! kernel `math_bench.comp` (its header lists every chain). Print-only: it asserts no speed,
//! only that each chain computed the function it names (a K=1 run against the host, at the
//! start of the test). Run on the device `INFR_DEV` names:
//!
//!   INFR_DEV=Vulkan1 cargo nextest run -p infr-vulkan --release --run-ignored all --no-capture \
//!     -E 'test(=ops::math_glsl_bench::tests::measure_math_glsl_against_the_builtins)'
//!
//! `INFR_MATH_BENCH_ELEMENTS` sets the elements per dispatch, `INFR_MATH_BENCH_ITERS` the chained
//! calls per element and `INFR_MATH_BENCH_REPS` the timed reps of each arm.
//!
//! The time is the GPU's own: the command buffer's timestamp pair (`llc`'s `gpu_secs`, the
//! mechanism `ForwardClock` and the per-op profiler read), or the wall time where the queue
//! writes none. The two arms of a function alternate (A, B, A, B, ...) after one warm-up each, so
//! clock drift lands on both; the figure is the median over the reps, with the min and the max
//! beside it.
//!
//! Not covered, and so not in the output: the internal helpers (`math_unpack`, `math_round_pack`
//! and the `*_traced` variants, which only the probe test calls), and the cost of the functions
//! in their production kernels. A chain is a latency-bound dependent sequence per invocation,
//! with every invocation of the device in flight, so the figure is the device's time per call
//! at full occupancy, not one call's latency.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its report lines as test output.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use infr_core::backend::{Backend, BufferUsage};
    use std::sync::Arc;

    /// Workgroup size of `math_bench.comp`.
    const WG: usize = 256;
    /// Most elements one dispatch takes: its workgroup count stays under the 65535 every Vulkan
    /// device must accept in x.
    const MAX_ELEMENTS: usize = crate::Recorder::MAX_GROUP_COUNT_X as usize * WG;
    /// A dispatch of this many elements fills a large GPU's lanes several times over.
    const DEFAULT_ELEMENTS: usize = 1 << 19;
    /// With [`DEFAULT_ELEMENTS`], a dispatch of milliseconds on a large GPU and a fraction of a
    /// second on an integrated one, which stays clear of a watchdog.
    const DEFAULT_ITERS: usize = 1024;
    const DEFAULT_REPS: usize = 9;
    /// Elements of the K=1 check.
    const CHECK_ELEMENTS: usize = 4096;
    /// The relative bound a built-in's result is held to in the check: looser than the ulp
    /// bounds the Vulkan spec's precision table gives these functions (`exp2`'s the loosest).
    const LOOSE: f32 = 1e-5;

    /// The chains' modes (see `math_bench.comp`): 0 to 7 call the library, the rest a baseline.
    const MODES: u32 = 17;

    /// One timed comparison: the library function's chain against a baseline's, over the same
    /// inputs (the function's, [`inputs`]).
    struct Row {
        name: &'static str,
        math: u32,
        baseline: u32,
        baseline_name: &'static str,
    }

    const ROWS: [Row; 9] = [
        Row {
            name: "math_div",
            math: 0,
            baseline: 8,
            baseline_name: "a / b",
        },
        Row {
            name: "math_sqrt",
            math: 1,
            baseline: 9,
            baseline_name: "sqrt",
        },
        Row {
            name: "math_rsqrt",
            math: 2,
            baseline: 10,
            baseline_name: "inversesqrt",
        },
        Row {
            name: "math_round",
            math: 3,
            baseline: 11,
            baseline_name: "round",
        },
        Row {
            name: "math_round_even",
            math: 4,
            baseline: 12,
            baseline_name: "roundEven",
        },
        Row {
            name: "math_exp2",
            math: 5,
            baseline: 13,
            baseline_name: "exp2",
        },
        // The product transform has two honest baselines: the product alone (what the library's
        // `p` costs), and the product with its error from a fused multiply-add (what a device
        // with one would use instead of the Dekker split).
        Row {
            name: "math_two_prod",
            math: 6,
            baseline: 14,
            baseline_name: "a * b",
        },
        Row {
            name: "math_two_prod",
            math: 6,
            baseline: 16,
            baseline_name: "a * b + fma error",
        },
        Row {
            name: "math_two_sum",
            math: 7,
            baseline: 15,
            baseline_name: "a + b",
        },
    ];

    /// The function a mode computes, as the index of its library mode.
    fn function(mode: u32) -> u32 {
        match mode {
            0..=7 => mode,
            8..=13 => mode - 8,
            14 | 16 => 6,
            15 => 7,
            _ => panic!("no such mode {mode}"),
        }
    }

    /// A small linear congruential sequence, so every run and every machine sees the same inputs.
    struct Lcg(u64);

    impl Lcg {
        /// The next value in [0, 1).
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u32 << 24) as f32
        }
    }

    /// The seeds `x` and operands `c` (as bits) of `n` chains of function `function`, from the
    /// ranges the function's call sites see. The seeds are in [0.5, 2). The operand is:
    /// - division: a divisor in [1.5, 8), so the chain `x / c + c` converges instead of growing;
    /// - root and inverse root: in [0.5, 64), added to the state, so the argument stays positive;
    /// - the roundings: in [-1000, 1000), with every fourth element the exact tie `m + 0.5` for
    ///   an even `m` (the one input where the two roundings, and the built-in's choice, differ);
    /// - `exp2`: an integer in [-10, 10], since `math_exp2` takes only integer exponents;
    /// - the two transforms: in [0.5, 0.9), so `x * c + c / 4` contracts to a fixed point.
    ///
    /// The significands are uniform random, which is what the division's and the root's
    /// correction steps depend on.
    fn inputs(function: u32, n: usize) -> (Vec<u32>, Vec<u32>) {
        let mut rng = Lcg(0x6d61_7468 + u64::from(function));
        let (mut xs, mut cs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let mut x = 0.5 + 1.5 * rng.unit();
            let u = rng.unit();
            let mut c = match function {
                0 => 1.5 + 6.5 * u,
                1 | 2 => 0.5 + 63.5 * u,
                3 | 4 => -1000.0 + 2000.0 * u,
                5 => (u * 21.0).floor() - 10.0,
                _ => 0.5 + 0.4 * u,
            };
            if matches!(function, 3 | 4) && i % 4 == 0 {
                // x * 0.5 + c is m + 0.5, with m = c even.
                x = 1.0;
                c = ((u * 50.0).floor() - 25.0) * 2.0;
            }
            xs.push(x.to_bits());
            cs.push(c.to_bits());
        }
        (xs, cs)
    }

    /// The shader's `vary`: `k` with its low 8 mantissa bits XORed with bits 9 to 16 of the state.
    fn vary(k: f32, v: f32) -> f32 {
        f32::from_bits(k.to_bits() ^ ((v.to_bits() >> 9) & 0xff))
    }

    /// What the host accepts a chain's one-step result as: any of `want`, to within `rel` of it
    /// (0: equal).
    struct Expect {
        want: [f32; 2],
        rel: f32,
    }

    impl Expect {
        fn one(want: f32, rel: f32) -> Self {
            Self {
                want: [want, want],
                rel,
            }
        }

        fn accepts(&self, got: f32) -> bool {
            self.want
                .iter()
                .any(|&w| got == w || (self.rel > 0.0 && (got - w).abs() <= self.rel * w.abs()))
        }
    }

    /// The host's result of one step of chain `mode` from state `x` and operand `c`: bit for bit
    /// where the chain calls a correctly rounded library function, within [`LOOSE`] where it
    /// calls a built-in (and either tie for the built-in `round`, whose tie direction Vulkan
    /// leaves to the driver).
    fn expect(mode: u32, x: f32, k: f32) -> Expect {
        // The step's operand: the exp2 chains use k as it is, the others its varied form.
        let c = if matches!(mode, 5 | 13) {
            k
        } else {
            vary(k, x)
        };
        let exact = |w| Expect::one(w, 0.0);
        let loose = |w| Expect::one(w, LOOSE);
        let half = x * 0.5 + c;
        // 2^a for the integer a the exp2 chains build from the state's bits.
        let exp2 = 2f32.powi((c + ((x.to_bits() >> 22) & 7) as f32) as i32);
        // The product's error term, exactly (f64 holds the 48-bit product).
        let prod_error = ((f64::from(x) * f64::from(c)) - f64::from(x * c)) as f32;
        let sum_error = ((f64::from(x) + f64::from(c)) - f64::from(x + c)) as f32;
        let two_prod = ((x * c) + prod_error) + c * 0.25;
        match mode {
            0 => exact(x / c + c),
            8 => loose(x / c + c),
            1 => exact((x + c).sqrt()),
            9 => loose((x + c).sqrt()),
            2 => exact(1.0 / (x + c).sqrt()),
            10 => loose(1.0 / (x + c).sqrt()),
            3 => exact(half.round()),
            11 => Expect {
                want: [half.round(), half.round_ties_even()],
                rel: 0.0,
            },
            4 => exact(half.round_ties_even()),
            12 => exact(half.round_ties_even()),
            5 => exact(exp2),
            13 => loose(exp2),
            6 => exact(two_prod),
            16 => loose(two_prod),
            14 => loose((x * c) + c * 0.25),
            7 => exact((((x + c) + sum_error) * 0.5) + c * 0.25),
            15 => loose((x + c) * 0.5 + c * 0.25),
            _ => panic!("no such mode {mode}"),
        }
    }

    /// The first few elements where chain `mode`'s one-step result `got` is not what the host
    /// computes, as (state, operand, got, wanted).
    fn misses(mode: u32, x: &[u32], c: &[u32], got: &[u32]) -> Vec<String> {
        x.iter()
            .zip(c)
            .zip(got)
            .filter_map(|((&x, &c), &g)| {
                let (x, c, g) = (f32::from_bits(x), f32::from_bits(c), f32::from_bits(g));
                let e = expect(mode, x, c);
                (!e.accepts(g)).then(|| format!("x {x} c {c}: got {g}, want {:?}", e.want[0]))
            })
            .take(8)
            .collect()
    }

    /// Median, min and max of `v`.
    fn summarize(mut v: Vec<f64>) -> (f64, f64, f64) {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let median = if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        };
        (median, v[0], v[n - 1])
    }

    /// `value`, the variable `key` as read, as a number above 0, or `default` when it is unset.
    /// The caller reads it with the name spelled out, so the config layer's env-read guard sees
    /// it.
    fn knob(
        key: &str,
        value: std::result::Result<String, std::env::VarError>,
        default: usize,
    ) -> usize {
        value.map_or(default, |s| {
            s.parse::<usize>()
                .ok()
                .filter(|&v| v > 0)
                .unwrap_or_else(|| panic!("{key}: expected a number above 0 (got {s:?})"))
        })
    }

    #[test]
    fn the_host_reference_tells_every_function_from_every_other() {
        // For each mode, the result of every mode of a different function is rejected on at
        // least one input of the mode's own range: a chain wired to the wrong function fails.
        for a in 0..MODES {
            let (xs, cs) = inputs(function(a), CHECK_ELEMENTS);
            // The built-in `round` may break a tie either way, so its result can equal roundEven's
            // on any input: nothing tells that chain from a roundEven one, by design.
            let tie_either_way = |b| a == 11 && function(b) == 4;
            for b in (0..MODES).filter(|&b| function(b) != function(a) && !tie_either_way(b)) {
                let rejected = xs.iter().zip(&cs).any(|(&x, &c)| {
                    let (x, c) = (f32::from_bits(x), f32::from_bits(c));
                    !expect(a, x, c).accepts(expect(b, x, c).want[0])
                });
                assert!(rejected, "mode {a} accepts mode {b}'s result everywhere");
            }
        }
    }

    #[test]
    fn a_math_function_and_its_baseline_agree_on_the_host() {
        for row in &ROWS {
            let (xs, cs) = inputs(function(row.math), CHECK_ELEMENTS);
            for (&x, &c) in xs.iter().zip(&cs) {
                let (x, c) = (f32::from_bits(x), f32::from_bits(c));
                let want = expect(row.math, x, c).want[0];
                assert!(
                    expect(row.baseline, x, c).accepts(want),
                    "{} and {} differ at x {x} c {c}: {want}",
                    row.name,
                    row.baseline_name
                );
            }
        }
    }

    #[test]
    fn the_rounding_inputs_include_ties_the_two_roundings_split_on() {
        let (xs, cs) = inputs(3, CHECK_ELEMENTS);
        let split = xs
            .iter()
            .zip(&cs)
            .filter(|&(&x, &c)| {
                let a = f32::from_bits(x) * 0.5 + f32::from_bits(c);
                a.round() != a.round_ties_even()
            })
            .count();
        assert!(split > 0, "no input separates round from roundEven");
    }

    #[test]
    fn the_operand_changes_with_the_state_and_stays_close_to_its_start() {
        let k = 3.7f32;
        let a = vary(k, 1.2345);
        let b = vary(k, 1.7654);
        assert_ne!(a, b, "the operand does not follow the state");
        for v in [a, b] {
            assert!((v - k).abs() <= k * 2f32.powi(-15), "{v} strays from {k}");
        }
        assert_eq!(
            vary(k, 1.0),
            k,
            "a state with clear bits leaves the operand alone"
        );
    }

    #[test]
    fn the_median_is_the_middle_value() {
        assert_eq!(summarize(vec![3.0, 1.0, 2.0]), (2.0, 1.0, 3.0));
        assert_eq!(summarize(vec![4.0, 1.0, 3.0, 2.0]), (2.5, 1.0, 4.0));
    }

    /// A knob that is set but not a number above 0 is an error, not the default.
    #[test]
    #[should_panic(expected = "INFR_MATH_BENCH_REPS")]
    fn a_zero_knob_is_refused() {
        knob("INFR_MATH_BENCH_REPS", Ok("0".to_string()), 9);
    }

    #[test]
    fn an_unset_knob_takes_its_default() {
        assert_eq!(
            knob(
                "INFR_MATH_BENCH_REPS",
                Err(std::env::VarError::NotPresent),
                9
            ),
            9
        );
    }

    struct Bench {
        be: VulkanBackend,
        x: Box<dyn infr_core::backend::Buffer>,
        c: Box<dyn infr_core::backend::Buffer>,
        out: Box<dyn infr_core::backend::Buffer>,
    }

    impl Bench {
        fn new(be: VulkanBackend, n: usize) -> Self {
            let buf = || be.alloc(n * 4, BufferUsage::Activations).unwrap();
            let (x, c, out) = (buf(), buf(), buf());
            Self { be, x, c, out }
        }

        /// Make `function`'s inputs the ones the next dispatches read.
        fn load(&self, function: u32, n: usize) -> (Vec<u32>, Vec<u32>) {
            let (xs, cs) = inputs(function, n);
            self.be
                .upload(self.x.as_ref(), bytemuck::cast_slice(&xs))
                .unwrap();
            self.be
                .upload(self.c.as_ref(), bytemuck::cast_slice(&cs))
                .unwrap();
            (xs, cs)
        }

        /// One dispatch of chain `mode`, its GPU seconds.
        fn run(&self, mode: u32, n: usize, iters: u32) -> f64 {
            self.be
                .gpu_secs(|rec| {
                    rec.math_bench_at(
                        self.x.as_ref(),
                        self.c.as_ref(),
                        self.out.as_ref(),
                        n,
                        mode,
                        iters,
                    )
                })
                .unwrap()
        }

        fn results(&self, n: usize) -> Vec<u32> {
            let mut bytes = vec![0u8; n * 4];
            self.be.download(self.out.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU (perf micro-bench)"]
    fn measure_math_glsl_against_the_builtins() {
        let n = knob(
            "INFR_MATH_BENCH_ELEMENTS",
            std::env::var("INFR_MATH_BENCH_ELEMENTS"),
            DEFAULT_ELEMENTS,
        );
        let iters = knob(
            "INFR_MATH_BENCH_ITERS",
            std::env::var("INFR_MATH_BENCH_ITERS"),
            DEFAULT_ITERS,
        );
        let reps = knob(
            "INFR_MATH_BENCH_REPS",
            std::env::var("INFR_MATH_BENCH_REPS"),
            DEFAULT_REPS,
        );
        assert!(
            n <= MAX_ELEMENTS && u32::try_from(iters).is_ok(),
            "INFR_MATH_BENCH_ELEMENTS is at most {MAX_ELEMENTS} \
             and INFR_MATH_BENCH_ITERS fits a u32"
        );
        let cfg = infr_testkit::env_device_config();
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
        else {
            return;
        };
        let caps = be.capabilities();
        println!(
            "device: {} ({}), driver {:?}",
            caps.name,
            if caps.integrated {
                "integrated"
            } else {
                "discrete"
            },
            be.shared.driver_id
        );
        println!(
            "{n} elements x {iters} chained calls per dispatch, {reps} timed reps per arm after \
             one warm-up each, arms alternated; ns per call is device time over elements x calls"
        );
        let untimed_before = be
            .shared
            .untimed_segments
            .load(std::sync::atomic::Ordering::Relaxed);
        let bench = Bench::new(be, n.max(CHECK_ELEMENTS));

        // The check: every chain, one call, against the host. A chain that ran another function,
        // or none, shows here.
        for mode in 0..MODES {
            let (xs, cs) = bench.load(function(mode), CHECK_ELEMENTS);
            bench.run(mode, CHECK_ELEMENTS, 1);
            let got = bench.results(CHECK_ELEMENTS);
            let bad = misses(mode, &xs, &cs, &got);
            assert!(
                bad.is_empty(),
                "chain {mode} does not compute its function: {bad:#?}"
            );
        }
        println!("check: all {MODES} chains match the host at one call per element");

        println!(
            "{:<16} {:<18} {:>12} {:>12} {:>12}  {:>12} {:>12} {:>12}  {:>8}",
            "function",
            "baseline",
            "fn ns/call",
            "min",
            "max",
            "base ns/call",
            "min",
            "max",
            "fn/base"
        );
        println!(
            "math_two_prod and math_two_sum against a plain a * b or a + b: the library arm also \
             adds its two halves (hi + lo), which the plain baseline does not, so that ratio \
             includes one add; the fma baseline adds both halves too"
        );
        println!(
            "every chain except exp2 also pays the same operand re-derivation (shift, and, xor) in \
             both arms, so those ratios understate the difference; exp2's ratio is not comparable \
             to the others"
        );
        let ns_per_call = |secs: f64| secs * 1e9 / (n as f64 * iters as f64);
        for row in &ROWS {
            bench.load(function(row.math), n);
            let (mode_a, mode_b) = (row.math, row.baseline);
            bench.run(mode_a, n, iters as u32);
            bench.run(mode_b, n, iters as u32);
            let (mut a, mut b) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
            for _ in 0..reps {
                a.push(ns_per_call(bench.run(mode_a, n, iters as u32)));
                b.push(ns_per_call(bench.run(mode_b, n, iters as u32)));
            }
            let (am, amin, amax) = summarize(a);
            let (bm, bmin, bmax) = summarize(b);
            println!(
                "{:<16} {:<18} {am:>12.5} {amin:>12.5} {amax:>12.5}  {bm:>12.5} {bmin:>12.5} \
                 {bmax:>12.5}  {:>7.2}x",
                row.name,
                row.baseline_name,
                am / bm
            );
        }
        let untimed = bench
            .be
            .shared
            .untimed_segments
            .load(std::sync::atomic::Ordering::Relaxed)
            - untimed_before;
        println!(
            "timestamps: {}",
            if untimed == 0 {
                "yes, every figure above is device time".to_string()
            } else {
                format!("NO, {untimed} segments were untimed and fell back to wall time")
            }
        );
    }
}
