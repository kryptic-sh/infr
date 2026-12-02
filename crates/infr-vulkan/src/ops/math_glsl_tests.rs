//! math.glsl against the CPU, bit for bit, through its probe kernel `math_test.comp`:
//! `math_div` against binary32 `/`, `math_sqrt` against `f32::sqrt`, `math_rsqrt` against the norms'
//! `1.0 / x.sqrt()`, and the two exact transforms against f64. A NaN matches any NaN: the CPU's
//! NaN bits are not specified (x86's default NaN is negative), so only "is NaN" is compared.
// Wrapped in its own `#[cfg(test)]` module, like every in-crate test, so the bare-print guard
// (`infr-core/tests/no_bare_print.rs`) reads its report lines as test output.
#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use rayon::prelude::*;

    /// Elements per dispatch: at 256 invocations a workgroup this stays under the 65535
    /// workgroups every Vulkan device must accept in x.
    const CHUNK: usize = 1 << 22;

    /// The probe's modes (see `math_test.comp`).
    const DIV: u32 = 0;
    const SQRT: u32 = 1;
    const RSQRT: u32 = 2;
    const TWO_PROD: u32 = 3;
    const TWO_SUM: u32 = 4;
    const SQRT_RANGE: u32 = 5;
    const DIV_RANGE: u32 = 6;
    const DIVISOR_RANGE: u32 = 7;
    const ROUND: u32 = 8;
    const EXP2: u32 = 9;

    /// The dividends the divisor sweep runs every divisor significand in [1, 2) against (every
    /// reciprocal estimate `math_div` makes, since it depends on the divisor's significand
    /// alone): 1, 1.5, the largest significand, one past 1, and pi.
    const SWEEP_DIVIDENDS: [u32; 5] = [
        0x3f80_0000,
        0x3fc0_0000,
        0x3fff_ffff,
        0x3f80_0001,
        0x4049_0fdb,
    ];
    /// The divisor sweep: every significand at exponent 0, [1, 2).
    const ONE: u32 = 0x3f80_0000;
    const SIGNIFICANDS: usize = 1 << 23;

    struct Probe {
        be: VulkanBackend,
        spv: Vec<u32>,
    }

    impl Probe {
        fn new() -> Self {
            Self {
                be: VulkanBackend::new().unwrap(),
                spv: crate::gemm::spv_words(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/math_test.spv"
                ))),
            }
        }

        /// One dispatch of `mode` over `n` elements: `x` is the input words, `per` the output
        /// words each element writes; with `steps`, the division and square-root modes write the
        /// correction steps taken instead of the result.
        fn dispatch(
            &self,
            mode: u32,
            base: u32,
            n: usize,
            x: &[u32],
            per: usize,
            steps: bool,
        ) -> Vec<u32> {
            assert!(n <= CHUNK);
            let k = self.be.kernel("math_test", &self.spv, 2, 16);
            let mut push = [0u8; 16];
            push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&mode.to_ne_bytes());
            push[8..12].copy_from_slice(&base.to_ne_bytes());
            push[12..16].copy_from_slice(&u32::from(steps).to_ne_bytes());
            let x: &[f32] = bytemuck::cast_slice(x);
            let out = self
                .be
                .run_kernel(k, &[x], n * per, &push, (n as u32).div_ceil(256))
                .unwrap();
            out.iter().map(|v| v.to_bits()).collect()
        }

        /// `mode` over every element of `x`, `arity` input words and `per` output words each,
        /// in dispatches of at most [`CHUNK`] elements.
        fn map(&self, mode: u32, x: &[u32], arity: usize, per: usize, steps: bool) -> Vec<u32> {
            x.chunks(CHUNK * arity)
                .flat_map(|c| self.dispatch(mode, 0, c.len() / arity, c, per, steps))
                .collect()
        }

        /// A range mode over the bits `base .. base + n`, `x0` its fixed operand, in dispatches
        /// of at most [`CHUNK`] elements.
        fn range(&self, mode: u32, base: u32, n: usize, x0: u32, steps: bool) -> Vec<u32> {
            (0..n)
                .step_by(CHUNK)
                .flat_map(|o| {
                    let m = CHUNK.min(n - o);
                    self.dispatch(mode, base + o as u32, m, &[x0], 1, steps)
                })
                .collect()
        }
    }

    /// The GPU's bits match the CPU's value: identical, or both NaN.
    fn same(got: u32, want: f32) -> bool {
        if want.is_nan() {
            f32::from_bits(got).is_nan()
        } else {
            got == want.to_bits()
        }
    }

    /// The first few inputs where the GPU and the CPU differ, as (inputs, GPU bits, CPU bits).
    fn misses(
        args: &[u32],
        arity: usize,
        got: &[u32],
        cpu: impl Fn(&[f32]) -> f32 + Sync,
    ) -> Vec<String> {
        let bad: Vec<String> = args
            .par_chunks(arity)
            .zip(got.par_iter())
            .filter_map(|(a, &g)| {
                let fa: Vec<f32> = a.iter().map(|&w| f32::from_bits(w)).collect();
                let w = cpu(&fa);
                (!same(g, w)).then(|| format!("{a:08x?} -> gpu {g:08x}, cpu {:08x}", w.to_bits()))
            })
            .collect();
        bad.into_iter().take(8).collect()
    }

    /// Edge inputs, both signs: zeros, subnormals (smallest, largest, a lone high bit), the
    /// normal range's ends, values one ulp around 1, 1.5 and 2, powers of two across the range,
    /// infinities, and quiet and signalling NaNs.
    fn specials() -> Vec<u32> {
        let pos = [
            0x0000_0000u32,
            0x0000_0001,
            0x0000_0002,
            0x0000_0003,
            0x0000_ffff,
            0x0040_0000,
            0x007f_fffe,
            0x007f_ffff,
            0x0080_0000,
            0x0080_0001,
            0x00ff_ffff,
            0x0c00_0000,
            0x2000_0000,
            0x3380_0000,
            0x3400_0000,
            0x3f7f_ffff,
            0x3f80_0000,
            0x3f80_0001,
            0x3fbf_ffff,
            0x3fc0_0000,
            0x3fff_ffff,
            0x4000_0000,
            0x4040_0000,
            0x4b80_0000,
            0x5f00_0000,
            0x7e80_0000,
            0x7f00_0000,
            0x7f7f_fffe,
            0x7f7f_ffff,
            0x7f80_0000,
            0x7f80_0001,
            0x7fc0_0000,
            0x7fff_ffff,
        ];
        pos.iter().flat_map(|&b| [b, b | 0x8000_0000]).collect()
    }

    /// A xorshift32 stream: fixed seeds, so a failure reproduces.
    fn rng(mut seed: u32) -> impl FnMut() -> u32 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        }
    }

    /// A positive normal with a random significand and the biased exponent `e`.
    fn with_exp(bits: u32, e: u32) -> u32 {
        (bits & 0x007f_ffff) | (e << 23)
    }

    /// Division pairs: every pair of [`specials`]; random bit patterns over the whole range
    /// (NaNs, infinities and subnormals included); normal operands with a normal quotient;
    /// quotients a hair either side of a rounding midpoint (the round bit's hard cases); and
    /// quotients around the underflow boundaries (2^-126, the subnormal range, 2^-149 and
    /// 2^-150) and the overflow boundary (2^128), where the result is rounded at a shifted
    /// position or saturates.
    fn div_pairs() -> Vec<u32> {
        let sp = specials();
        let mut v: Vec<u32> = sp
            .iter()
            .flat_map(|&a| sp.iter().flat_map(move |&b| [a, b]))
            .collect();
        let mut next = rng(0x2545_f491);
        for _ in 0..1 << 20 {
            v.extend([next(), next()]);
        }
        for _ in 0..1 << 20 {
            let (a, b) = (next(), next());
            v.extend([with_exp(a, 100 + a % 55), with_exp(b, 100 + b % 55)]);
        }
        for _ in 0..1 << 18 {
            let b = f32::from_bits(with_exp(next(), 127));
            let q = f32::from_bits(with_exp(next(), 127)) as f64;
            let a = (b as f64 * (q + 2f64.powi(-24))) as f32;
            for d in -1i32..=1 {
                v.extend([a.to_bits().wrapping_add_signed(d), b.to_bits()]);
            }
        }
        // k is the quotient's biased exponent before rounding: a's minus b's, plus 127.
        for k in (-26i32..=2).chain(252..=256) {
            for _ in 0..1 << 13 {
                let eb = if k < 128 {
                    160 + next() % 90
                } else {
                    1 + next() % 100
                } as i32;
                let ea = eb + k - 127;
                if (1..255).contains(&ea) {
                    v.extend([with_exp(next(), ea as u32), with_exp(next(), eb as u32)]);
                }
            }
        }
        for _ in 0..1 << 16 {
            let (a, b) = (next(), next());
            // A subnormal over a small normal, and a normal over a subnormal.
            v.extend([a & 0x007f_ffff, with_exp(b, 100 + b % 40)]);
            v.extend([with_exp(a, 100 + a % 40), b & 0x007f_ffff]);
        }
        v
    }

    /// Square-root inputs: every bit pattern in [1, 4), which is every significand at both
    /// exponent parities (every normal root is one of these scaled by a power of two); every
    /// positive subnormal; random bit patterns; [`specials`]; and squares of rounding
    /// midpoints, a hair either side, where the round bit is hardest.
    fn sqrt_inputs() -> Vec<u32> {
        let mut v: Vec<u32> = (0x3f80_0000u32..0x4080_0000).collect();
        v.extend(1u32..0x0080_0000);
        let mut next = rng(0x9e37_79b9);
        v.extend((0..1 << 20).map(|_| next()));
        v.extend(specials());
        for _ in 0..1 << 18 {
            let m = f32::from_bits(with_exp(next(), 127)) as f64 + 2f64.powi(-24);
            let x = (m * m) as f32;
            for d in -1i32..=1 {
                v.push(x.to_bits().wrapping_add_signed(d));
            }
        }
        v
    }

    /// `math_round`'s inputs: the special values; the exact .5 ties `k + 0.5` over a wide integer
    /// range with one ulp either side of each (the cases that separate round-half-away from
    /// round-half-even); the ties that round up to each power of two; every significand in
    /// [0.5, 2) (every rounding position below 2); and random bit patterns.
    fn round_inputs() -> Vec<u32> {
        let mut v = specials();
        for k in -(1i32 << 20)..1i32 << 20 {
            let b = (k as f32 + 0.5).to_bits();
            for d in -1i32..=1 {
                v.push(b.wrapping_add_signed(d));
                v.push((b | 0x8000_0000).wrapping_add_signed(d));
            }
        }
        for e in 0..=23u32 {
            let b = ((1u32 << e) as f32 - 0.5).to_bits();
            for d in -1i32..=1 {
                v.push(b.wrapping_add_signed(d));
                v.push((b | 0x8000_0000).wrapping_add_signed(d));
            }
        }
        v.extend(0x3f00_0000u32..0x4000_0000); // [0.5, 2), every significand
        let mut next = rng(0x1f83_d9ab);
        v.extend((0..1 << 20).map(|_| next()));
        v
    }

    /// The CPU's `math_exp2`: exact `2^n` for an integer-valued `n` (built from the exponent bits
    /// the way `powi(2.0, n)` is exact), NaN for a non-integer, and `2^x`'s special values.
    fn cpu_exp2(x: f32) -> f32 {
        if x.is_nan() {
            return f32::NAN;
        }
        if x.is_infinite() {
            return if x > 0.0 { f32::INFINITY } else { 0.0 };
        }
        if x.fract() != 0.0 {
            return f32::NAN;
        }
        if x > 127.0 {
            return f32::INFINITY;
        }
        if x < -149.0 {
            return 0.0;
        }
        let n = x as i32;
        if n >= -126 {
            f32::from_bits(((n + 127) as u32) << 23)
        } else {
            f32::from_bits(1u32 << (n + 149) as u32)
        }
    }

    /// `math_exp2`'s inputs: the special values; every integer exponent in [-200, 128] with one
    /// ulp either side (a non-integer there must give NaN); every positive subnormal (none is an
    /// integer); and random bit patterns.
    fn exp2_inputs() -> Vec<u32> {
        let mut v = specials();
        for n in -200i32..=128 {
            let b = (n as f32).to_bits();
            for d in -1i32..=1 {
                v.push(b.wrapping_add_signed(d));
            }
        }
        v.extend(1u32..0x0080_0000);
        let mut next = rng(0x5bd1_e995);
        v.extend((0..1 << 20).map(|_| next()));
        v
    }

    /// Every math.glsl function against the CPU, bit for bit (see the module doc). Red when
    /// any rounding step drops a bit: the sweeps cover every significand of the square root,
    /// every divisor significand against a few dividends, the division's midpoint, underflow and
    /// overflow cases, the rounding ties on both sides of every integer up to 2^20, and every
    /// integer exponent of the NVFP4 `exp2`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn math_glsl_matches_cpu() {
        let p = Probe::new();

        let pairs = div_pairs();
        let got = p.map(DIV, &pairs, 2, 1, false);
        let bad = misses(&pairs, 2, &got, |a| a[0] / a[1]);
        assert!(bad.is_empty(), "math_div differs from a / b: {bad:#?}");

        for a in SWEEP_DIVIDENDS {
            let got = p.range(DIVISOR_RANGE, ONE, SIGNIFICANDS, a, false);
            let fa = f32::from_bits(a);
            let bad: Vec<_> = got
                .par_iter()
                .enumerate()
                .filter_map(|(i, &g)| {
                    let b = ONE + i as u32;
                    let w = fa / f32::from_bits(b);
                    (!same(g, w)).then_some((b, g, w.to_bits()))
                })
                .collect();
            let bad: Vec<_> = bad.into_iter().take(8).collect();
            assert!(
                bad.is_empty(),
                "math_div({fa:e}, _) differs from the CPU: {bad:08x?}"
            );
        }

        let xs = sqrt_inputs();
        let got = p.map(SQRT, &xs, 1, 1, false);
        let bad = misses(&xs, 1, &got, |a| a[0].sqrt());
        assert!(bad.is_empty(), "math_sqrt differs from sqrt: {bad:#?}");

        let got = p.map(RSQRT, &xs, 1, 1, false);
        let bad = misses(&xs, 1, &got, |a| 1.0 / a[0].sqrt());
        assert!(bad.is_empty(), "math_rsqrt differs from 1 / sqrt: {bad:#?}");

        // The exact transforms, within their stated domains: products of operands within 2^40
        // of 1 (no overflow, the low parts normal) and sums of operands within 2^12 of 1 (the
        // exact sum fits f64). Each is the binary32 operation's result plus an exact remainder.
        let mut next = rng(0x6c07_8965);
        let mut operands = |span: u32| -> Vec<u32> {
            (0..1 << 20)
                .flat_map(|_| {
                    let (a, b) = (next(), next());
                    let sign = |w: u32| w & 0x8000_0000;
                    [
                        sign(a) | with_exp(a, 127 - span + a % (2 * span + 1)),
                        sign(b) | with_exp(b, 127 - span + b % (2 * span + 1)),
                    ]
                })
                .collect()
        };
        type Exact = fn(f32, f32) -> (f32, f64);
        let cases: [(&str, u32, u32, Exact); 2] = [
            ("math_two_prod", TWO_PROD, 40, |a, b| {
                (a * b, a as f64 * b as f64)
            }),
            ("math_two_sum", TWO_SUM, 12, |a, b| {
                (a + b, a as f64 + b as f64)
            }),
        ];
        for (name, mode, span, exact) in cases {
            let args = operands(span);
            let got = p.map(mode, &args, 2, 2, false);
            let bad: Vec<_> = args
                .chunks(2)
                .zip(got.chunks(2))
                .filter(|(a, g)| {
                    let (hi, sum) = exact(f32::from_bits(a[0]), f32::from_bits(a[1]));
                    let (gh, gl) = (f32::from_bits(g[0]), f32::from_bits(g[1]));
                    g[0] != hi.to_bits() || gh as f64 + gl as f64 != sum
                })
                .take(8)
                .map(|(a, g)| (a.to_vec(), g.to_vec()))
                .collect();
            assert!(bad.is_empty(), "{name} is not exact: {bad:08x?}");
        }
        let rounds = round_inputs();
        let got = p.map(ROUND, &rounds, 1, 1, false);
        let bad = misses(&rounds, 1, &got, |a| a[0].round());
        assert!(
            bad.is_empty(),
            "math_round differs from f32::round (ties away from zero): {bad:#?}"
        );

        let exps = exp2_inputs();
        let got = p.map(EXP2, &exps, 1, 1, false);
        let bad = misses(&exps, 1, &got, |a| cpu_exp2(a[0]));
        assert!(
            bad.is_empty(),
            "math_exp2 differs from the CPU's exact 2^n: {bad:#?}"
        );

        println!(
            "math.glsl: {} divisions, {} x 2^23 over every divisor significand, {} square roots \
             and inverse square roots, 2 x {} exact transforms, {} roundings and {} exp2s, bit \
             for bit",
            pairs.len() / 2,
            SWEEP_DIVIDENDS.len(),
            xs.len(),
            1 << 20,
            rounds.len(),
            exps.len()
        );
    }

    /// `MATH_CORRECTION_STEPS`, read from math.glsl so the test and the shader cannot disagree.
    fn correction_bound() -> u32 {
        let src = include_str!("../../shaders/math.glsl");
        let line = src
            .lines()
            .find(|l| l.starts_with("const int MATH_CORRECTION_STEPS = "))
            .expect("math.glsl declares MATH_CORRECTION_STEPS");
        line.trim_start_matches("const int MATH_CORRECTION_STEPS = ")
            .trim_end_matches(';')
            .parse()
            .expect("MATH_CORRECTION_STEPS is an integer literal")
    }

    /// The correction steps `math_div` and `math_sqrt` take stay strictly below
    /// `MATH_CORRECTION_STEPS`, the most their loops allow: a function that reached it may have
    /// stopped short of the truncated result, and one that comes near it says the float
    /// estimate has lost its margin. Over `math_glsl_matches_cpu`'s division pairs, every divisor
    /// significand against [`SWEEP_DIVIDENDS`] (every reciprocal estimate) and the square-root
    /// inputs (every inverse-root estimate: every significand at both exponent parities).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn math_corrections_stay_below_their_bound() {
        let p = Probe::new();
        let bound = correction_bound();
        let max = |v: &[u32]| v.par_iter().copied().max().unwrap_or(0);
        let pairs = div_pairs();
        let mut div = max(&p.map(DIV, &pairs, 2, 1, true));
        for a in SWEEP_DIVIDENDS {
            div = div.max(max(&p.range(DIVISOR_RANGE, ONE, SIGNIFICANDS, a, true)));
        }
        let sqrt = max(&p.map(SQRT, &sqrt_inputs(), 1, 1, true));
        println!(
            "math.glsl: at most {div} correction steps in math_div, {sqrt} in math_sqrt, \
             bound {bound}"
        );
        assert!(
            div < bound && sqrt < bound,
            "math_div took {div} and math_sqrt {sqrt} correction steps; MATH_CORRECTION_STEPS is \
             {bound}"
        );
    }

    /// The divisors `math_glsl_matches_cpu_on_every_input` runs every dividend against: 3, pi,
    /// sqrt 2, 0.1 and 999 (non-terminating binary quotients at several exponents), the largest
    /// significand and one past 1 (the reciprocal estimate's ends), 2 and 2^24 (exact quotients,
    /// so every subnormal result whose shifted-out bits are exactly half a step is a tie, at every
    /// shift from 1 to 25), a mid-range subnormal, and the smallest subnormal and the largest
    /// finite value (every quotient overflows or underflows).
    const EXHAUSTIVE_DIVISORS: [u32; 12] = [
        0x4040_0000,
        0x4049_0fdb,
        0x3fb5_04f3,
        0x3dcc_cccd,
        0x4479_c000,
        0x3fff_ffff,
        0x3f80_0001,
        0x4000_0000,
        0x4b80_0000,
        0x0012_3457,
        0x0000_0001,
        0x7f7f_ffff,
    ];

    /// `math_sqrt` over all 2^32 inputs, and `math_div` over all 2^32 dividends for each of
    /// [`EXHAUSTIVE_DIVISORS`], bit for bit against the CPU.
    #[test]
    #[ignore = "exhaustive: requires a Vulkan GPU; 2^32 inputs per function and divisor, run in \
                release"]
    fn math_glsl_matches_cpu_on_every_input() {
        let p = Probe::new();
        let sweep = |name: &str, mode: u32, b: u32, cpu: &(dyn Fn(f32) -> f32 + Sync)| {
            let mut bad = Vec::new();
            for base in (0..1u64 << 32).step_by(CHUNK) {
                let got = p.dispatch(mode, base as u32, CHUNK, &[b], 1, false);
                bad.extend(
                    got.par_iter()
                        .enumerate()
                        .filter_map(|(i, &g)| {
                            let x = base as u32 + i as u32;
                            let w = cpu(f32::from_bits(x));
                            (!same(g, w)).then_some((x, g, w.to_bits()))
                        })
                        .collect::<Vec<_>>(),
                );
                bad.truncate(8);
            }
            assert!(bad.is_empty(), "{name} differs from the CPU: {bad:08x?}");
        };
        sweep("math_sqrt", SQRT_RANGE, 0, &|x| x.sqrt());
        for b in EXHAUSTIVE_DIVISORS {
            let fb = f32::from_bits(b);
            sweep(&format!("math_div(_, {fb:e})"), DIV_RANGE, b, &|x| x / fb);
        }
        println!(
            "math.glsl: all 2^32 square roots and 2^32 dividends over {} divisors, bit for bit",
            EXHAUSTIVE_DIVISORS.len()
        );
    }
}
